# Copyright 2026 python-tuf contributors
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tests for the SimpleRepository example in examples/repository.

The repository example is not part of the python-tuf package, so it is loaded
directly from the source tree with importlib. The tests cover the optimistic
concurrency control of metadata publishing, the shared version history between
local edits and offline role imports and the metadata_bytes() reader API.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
import unittest
from pathlib import Path

from securesystemslib.signer import CryptoSigner, Signer

from tests import utils
from tuf.api.exceptions import ConcurrentEditError
from tuf.api.metadata import (
    DelegatedRole,
    Delegations,
    Metadata,
    MetaFile,
    Signature,
    TargetFile,
)
from tuf.api.serialization.json import JSONSerializer
from tuf.repository import AbortEdit

_EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "repository"
    / "_simplerepo.py"
)
_spec = importlib.util.spec_from_file_location("simplerepo_example", _EXAMPLE)
assert _spec is not None and _spec.loader is not None
simplerepo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(simplerepo)
SimpleRepository = simplerepo.SimpleRepository


class SlowSigner(CryptoSigner):
    """CryptoSigner whose sign() blocks, to simulate a slow signing step."""

    def __init__(self, signer: CryptoSigner, delay: float) -> None:
        super().__init__(signer._private_key, signer.public_key)
        self._delay = delay

    def sign(self, payload: bytes) -> Signature:
        time.sleep(self._delay)
        return super().sign(payload)


class TestSimpleRepository(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = SimpleRepository()

    def test_initial_versions(self) -> None:
        for role in ["root", "timestamp", "snapshot", "targets"]:
            self.assertEqual(1, len(self.repo.role_cache[role]))
            self.assertEqual(1, self.repo.role_cache[role][-1].signed.version)
        self.assertEqual(1, self.repo.snapshot_info.version)
        self.assertEqual(1, self.repo.targets_infos["targets.json"].version)

    def test_edit_publishes_base_plus_one(self) -> None:
        # an unpublished role starts from version 0 and publishes v1
        signer = CryptoSigner.generate_ecdsa()
        self.repo.signer_cache["newrole"].append(signer)
        with self.repo.edit_targets() as targets:
            targets.delegations = Delegations(
                {},
                {"newrole": DelegatedRole("newrole", [], 1, True, [])},
            )
            targets.add_key(signer.public_key, "newrole")
        with self.repo.edit("newrole"):
            pass
        self.assertEqual(1, self.repo.targets("newrole").version)

        # the next edit is based on v1 and publishes v2
        with self.repo.edit("newrole"):
            pass
        self.assertEqual(2, self.repo.targets("newrole").version)
        self.assertEqual(2, self.repo.targets_infos["newrole.json"].version)

    def test_concurrent_edits_only_first_commits(self) -> None:
        first = self.repo.edit_targets()
        second = self.repo.edit_targets()
        t1 = first.__enter__()
        t2 = second.__enter__()
        t1.targets["a"] = TargetFile.from_data("a", b"a")
        t2.targets["b"] = TargetFile.from_data("b", b"b")

        first.__exit__(None, None, None)
        self.assertEqual(2, self.repo.targets().version)
        self.assertIn("a", self.repo.targets().targets)
        self.assertEqual(2, len(self.repo.role_cache["targets"]))

        with self.assertRaises(ConcurrentEditError):
            second.__exit__(None, None, None)

        # the stale draft changed nothing and consumed no version
        self.assertEqual(2, self.repo.targets().version)
        self.assertEqual(2, len(self.repo.role_cache["targets"]))
        self.assertNotIn("b", self.repo.targets().targets)
        self.assertEqual(2, self.repo.targets_infos["targets.json"].version)

        # the caller can reopen, reapply and publish
        with self.repo.edit_targets() as targets:
            targets.targets["b"] = TargetFile.from_data("b", b"b")
        self.assertEqual(3, self.repo.targets().version)
        self.assertIn("b", self.repo.targets().targets)

    def test_draft_mutated_after_exit_is_not_published(self) -> None:
        with self.repo.edit_targets() as targets:
            targets.targets["a"] = TargetFile.from_data("a", b"a")
        version = self.repo.targets().version

        # mutate the Signed object the caller still holds after exit
        targets.targets["b"] = TargetFile.from_data("b", b"b")

        self.assertEqual(version, self.repo.targets().version)
        self.assertNotIn("b", self.repo.targets().targets)
        self.assertEqual(
            self.repo.metadata_bytes("targets", version),
            self.repo.metadata_bytes("targets"),
        )

    def test_abort_edit_writes_nothing(self) -> None:
        version = self.repo.targets().version
        history = len(self.repo.role_cache["targets"])

        # edit() swallows AbortEdit so the with-block exits normally
        def abort() -> None:
            with self.repo.edit_targets() as targets:
                targets.targets["a"] = TargetFile.from_data("a", b"a")
                raise AbortEdit

        abort()
        self.assertEqual(version, self.repo.targets().version)
        self.assertEqual(history, len(self.repo.role_cache["targets"]))
        self.assertNotIn("a", self.repo.targets().targets)

    def test_signing_failure_writes_nothing(self) -> None:
        signers = list(self.repo.signer_cache["targets"])
        self.repo.signer_cache["targets"].clear()
        version = self.repo.targets().version
        history = len(self.repo.role_cache["targets"])
        try:
            with (
                self.assertRaises(ValueError),
                self.repo.edit_targets() as targets,
            ):
                targets.targets["a"] = TargetFile.from_data("a", b"a")
        finally:
            self.repo.signer_cache["targets"].extend(signers)

        self.assertEqual(version, self.repo.targets().version)
        self.assertEqual(history, len(self.repo.role_cache["targets"]))
        self.assertNotIn("a", self.repo.targets().targets)

    def test_verification_failure_writes_nothing(self) -> None:
        signer = CryptoSigner.generate_ecdsa()
        self.repo.signer_cache["delegated"].append(signer)
        with self.repo.edit_targets() as targets:
            role = DelegatedRole("delegated", [], 1, True, ["delegated/*"])
            targets.delegations = Delegations({}, {"delegated": role})
            targets.add_key(signer.public_key, "delegated")
        with self.repo.edit("delegated"):
            pass

        # rotate the delegated key without updating the local signer
        new_signer = CryptoSigner.generate_ecdsa()
        with self.repo.edit_targets() as targets:
            targets.revoke_key(signer.public_key.keyid, "delegated")
            targets.add_key(new_signer.public_key, "delegated")

        version = self.repo.targets("delegated").version
        history = len(self.repo.role_cache["delegated"])
        with (
            self.assertRaises(ValueError),
            self.repo.edit("delegated") as targets,
        ):
            targets.targets["delegated/a"] = TargetFile.from_data(
                "delegated/a", b"a"
            )

        self.assertEqual(version, self.repo.targets("delegated").version)
        self.assertEqual(history, len(self.repo.role_cache["delegated"]))

        # fixing the signer allows the next publish
        self.repo.signer_cache["delegated"].clear()
        self.repo.signer_cache["delegated"].append(new_signer)
        with self.repo.edit("delegated") as targets:
            targets.targets["delegated/a"] = TargetFile.from_data(
                "delegated/a", b"a"
            )
        self.assertEqual(version + 1, self.repo.targets("delegated").version)

    def test_publish_updates_history_index_and_infos_together(self) -> None:
        with self.repo.edit_targets() as targets:
            targets.targets["a"] = TargetFile.from_data("a", b"a")

        self.assertEqual(2, self.repo.targets().version)
        self.assertEqual(2, len(self.repo.role_cache["targets"]))
        self.assertEqual(2, self.repo.targets_infos["targets.json"].version)
        self.assertEqual(
            self.repo.role_cache["targets"][-1].signed.version,
            self.repo.targets_infos["targets.json"].version,
        )

    def test_submit_role_shares_version_history(self) -> None:
        signer = self._delegate("offline")

        # offline signed v1 is the first version of the role
        data = self._offline_metadata("offline", signer, 1)
        self.assertTrue(self.repo.submit_role("offline", data))
        self.assertEqual(1, self.repo.targets("offline").version)
        self.assertEqual(data, self.repo.metadata_bytes("offline", 1))

        # a local edit continues the same history as v2
        with self.repo.edit("offline"):
            pass
        self.assertEqual(2, self.repo.targets("offline").version)

        # offline signed v3 is accepted on top of the local v2
        data = self._offline_metadata("offline", signer, 3)
        self.assertTrue(self.repo.submit_role("offline", data))
        self.assertEqual(3, self.repo.targets("offline").version)
        self.assertEqual(data, self.repo.metadata_bytes("offline", 3))

    def test_submit_role_conflict_returns_false(self) -> None:
        signer = self._delegate("offline")
        first = self._offline_metadata("offline", signer, 1)
        self.assertTrue(self.repo.submit_role("offline", first))

        # another v1 loses the race for the same version number
        duplicate = self._offline_metadata("offline", signer, 1)
        self.assertFalse(self.repo.submit_role("offline", duplicate))
        self.assertEqual(1, len(self.repo.role_cache["offline"]))

        # a local commit and a concurrent offline import also conflict
        with self.repo.edit("offline"):
            pass
        stale = self._offline_metadata("offline", signer, 2)
        self.assertFalse(self.repo.submit_role("offline", stale))
        self.assertEqual(2, self.repo.targets("offline").version)

    def test_submit_role_validation(self) -> None:
        signer = self._delegate("offline")

        # top-level roles are not accepted
        data = self._offline_metadata("offline", signer, 1)
        self.assertFalse(self.repo.submit_role("targets", data))

        # target paths must stay under the role namespace
        bad = self._offline_metadata("offline", signer, 1)
        md = Metadata.from_bytes(bad)
        md.signed.targets["elsewhere"] = TargetFile.from_data("elsewhere", b"x")
        self.assertFalse(
            self.repo.submit_role("offline", md.to_bytes(JSONSerializer()))
        )

        # unsigned metadata is rejected
        unsigned = Metadata.from_bytes(
            self._offline_metadata("offline", signer, 1)
        )
        unsigned.signatures.clear()
        self.assertFalse(
            self.repo.submit_role(
                "offline", unsigned.to_bytes(JSONSerializer())
            )
        )

        # out of sequence version is rejected and consumes no version
        jump = self._offline_metadata("offline", signer, 7)
        self.assertFalse(self.repo.submit_role("offline", jump))
        self.assertEqual(0, len(self.repo.role_cache["offline"]))
        self.assertIsNone(self.repo.metadata_bytes("offline", 1))

    def test_other_roles_commit_while_signing_blocks(self) -> None:
        signer = SlowSigner(CryptoSigner.generate_ecdsa(), 0.3)
        self.repo.signer_cache["slow"].append(signer)
        with self.repo.edit_targets() as targets:
            role = DelegatedRole("slow", [], 1, True, ["slow/*"])
            targets.delegations = Delegations({}, {"slow": role})
            targets.add_key(signer.public_key, "slow")
        with self.repo.edit("slow"):
            pass

        error: list[BaseException] = []

        def slow_publish() -> None:
            try:
                with self.repo.edit("slow"):
                    pass
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)

        thread = threading.Thread(target=slow_publish)
        thread.start()
        time.sleep(0.05)  # make sure the slow signing is in progress

        # readers still see the published v1 while signing is blocked
        self.assertEqual(1, self.repo.targets("slow").version)
        self.assertIsNotNone(self.repo.metadata_bytes("slow", 1))

        # another role commits without waiting for the slow signer
        with self.repo.edit_targets() as targets:
            targets.targets["a"] = TargetFile.from_data("a", b"a")
        targets_version = self.repo.targets().version
        thread.join()

        self.assertEqual([], error)
        self.assertGreater(targets_version, 1)
        self.assertEqual(2, self.repo.targets("slow").version)

    def test_snapshot_and_timestamp_use_consistent_index(self) -> None:
        signer = self._delegate("offline")
        self.repo.submit_role(
            "offline", self._offline_metadata("offline", signer, 1)
        )
        self.repo.do_snapshot()
        self.repo.do_timestamp()

        snapshot = self.repo.snapshot()
        self.assertEqual(
            self.repo.targets().version, snapshot.meta["targets.json"].version
        )
        self.assertEqual(1, snapshot.meta["offline.json"].version)
        self.assertEqual(
            snapshot.version, self.repo.timestamp().snapshot_meta.version
        )

        # a version published after the snapshot is left to the next update
        with self.repo.edit("offline"):
            pass
        created, _ = self.repo.do_snapshot()
        self.assertTrue(created)
        self.assertEqual(2, self.repo.snapshot().meta["offline.json"].version)
        created, _ = self.repo.do_snapshot()
        self.assertFalse(created)
        self.repo.do_timestamp()
        created, _ = self.repo.do_timestamp()
        self.assertFalse(created)

    def test_metadata_bytes_latest_and_versioned(self) -> None:
        with self.repo.edit_targets() as targets:
            targets.targets["a"] = TargetFile.from_data("a", b"a")
        latest = self.repo.metadata_bytes("targets")
        self.assertIsNotNone(latest)
        self.assertEqual(latest, self.repo.metadata_bytes("targets", None))
        self.assertEqual(latest, self.repo.metadata_bytes("targets", 2))

        first = self.repo.metadata_bytes("targets", 1)
        self.assertIsNotNone(first)
        self.assertNotEqual(first, latest)

        # bytes are stable across further publishes
        with self.repo.edit_targets() as targets:
            targets.targets["b"] = TargetFile.from_data("b", b"b")
        self.assertEqual(first, self.repo.metadata_bytes("targets", 1))
        self.assertEqual(latest, self.repo.metadata_bytes("targets", 2))

        # stored object reserializes to the same published bytes
        stored = self.repo.role_cache["targets"][1]
        self.assertEqual(latest, stored.to_bytes(JSONSerializer()))

    def test_metadata_bytes_missing_returns_none(self) -> None:
        self.assertIsNone(self.repo.metadata_bytes("unknown"))
        self.assertIsNone(self.repo.metadata_bytes("unknown", 1))
        self.assertIsNone(self.repo.metadata_bytes("targets", 99))

    def test_metadata_bytes_invalid_version_raises(self) -> None:
        for invalid in (0, -1, True, False, 1.5, "2"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.repo.metadata_bytes("targets", invalid)

    def test_indexes_are_independent_copies(self) -> None:
        infos = self.repo.targets_infos
        infos["targets.json"] = MetaFile(99)
        self.assertEqual(1, self.repo.targets_infos["targets.json"].version)
        info = self.repo.snapshot_info
        info.version = 99
        self.assertEqual(1, self.repo.snapshot_info.version)

    def _delegate(self, rolename: str) -> Signer:
        signer = CryptoSigner.generate_ecdsa()
        # make the signer available to local edits of the delegated role as
        # well as to the offline signing helper
        self.repo.signer_cache[rolename].append(signer)
        with self.repo.edit_targets() as targets:
            if targets.delegations is None:
                targets.delegations = Delegations({}, {})
            targets.delegations.roles[rolename] = DelegatedRole(
                rolename, [], 1, True, [f"{rolename}/*"]
            )
            targets.add_key(signer.public_key, rolename)
        return signer

    @staticmethod
    def _offline_metadata(rolename: str, signer: Signer, version: int) -> bytes:
        md = Metadata(
            simplerepo.Targets(
                version=version,
                targets={
                    f"{rolename}/file": TargetFile.from_data(
                        f"{rolename}/file", b"content"
                    )
                },
            )
        )
        md.sign(signer, append=True)
        return md.to_bytes(JSONSerializer())


if __name__ == "__main__":
    utils.configure_test_logging(sys.argv)
    unittest.main()
