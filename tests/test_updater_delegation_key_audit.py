# Copyright 2025, the TUF contributors
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test ``Updater.audit_delegation_keys()`` and delegation key revocation.

The module docstring of ``TestDelegationKeyAudit`` contains a full usage
example. The tests use ``tests.repository_simulator.RepositorySimulator`` to
build small delegation graphs, refresh an ``Updater`` and check how revoking a
single delegated signing key affects finding a target.
"""

from __future__ import annotations

import datetime as dt
import os
import sys
import tempfile
import unittest

from securesystemslib.signer import CryptoSigner

from tests import utils
from tests.repository_simulator import RepositorySimulator
from tuf.api.exceptions import (
    BadVersionNumberError,
    DownloadError,
    DownloadHTTPError,
    ExpiredMetadataError,
    RepositoryError,
    UnsignedMetadataError,
)
from tuf.api.metadata import DelegatedRole, Targets
from tuf.ngclient import Updater
from tuf.ngclient.config import EnvelopeType, UpdaterConfig


class TestDelegationKeyAudit(unittest.TestCase):
    """Usage example and tests for ``audit_delegation_keys()``.

    Example::

        from tests.repository_simulator import RepositorySimulator
        from tuf.api.metadata import DelegatedRole, Targets
        from tuf.ngclient import Updater

        sim = RepositorySimulator()

        # Delegate "a/*" to role "A" and "b/*" to role "B"
        sim.add_delegation(
            "targets",
            DelegatedRole("A", [], 1, False, ["a/*"]),
            Targets(expires=sim.safe_expiry),
        )
        sim.add_delegation(
            "targets",
            DelegatedRole("B", [], 1, False, ["b/*"]),
            Targets(expires=sim.safe_expiry),
        )
        sim.add_target("A", b"data from A", "a/file")
        sim.add_target("B", b"data from B", "b/file")
        sim.targets.version += 1
        sim.update_snapshot()

        updater = Updater(
            metadata_dir,
            "https://example.com/metadata/",
            target_dir,
            "https://example.com/targets/",
            fetcher=sim,
        )
        updater.refresh()

        key_a = sim.targets.delegations.roles["A"].keyids[0]
        key_b = sim.targets.delegations.roles["B"].keyids[0]

        # "a/file" is delegated to A only: revoking A's key makes it disappear
        result = updater.audit_delegation_keys("a/file", [key_a, key_b])
        assert result[key_a] == "missing"
        assert result[key_b] == "same"
    """

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.metadata_dir = os.path.join(self.temp_dir.name, "metadata")
        self.targets_dir = os.path.join(self.temp_dir.name, "targets")
        os.mkdir(self.metadata_dir)
        os.mkdir(self.targets_dir)
        self.sim = RepositorySimulator()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    # Helper methods

    def _add_delegation(
        self,
        delegator: str,
        name: str,
        paths: list[str] | None = None,
        terminating: bool = False,
        threshold: int = 1,
    ) -> None:
        """Add a delegation with a fresh delegated Targets metadata."""
        role = DelegatedRole(name, [], threshold, terminating, paths or ["*"])
        self.sim.add_delegation(
            delegator, role, Targets(expires=self.sim.safe_expiry)
        )

    def _delegation_role(self, delegator: str, name: str) -> DelegatedRole:
        if delegator == Targets.type:
            targets = self.sim.targets
        else:
            targets = self.sim.md_delegates[delegator].signed
        assert targets.delegations is not None
        assert targets.delegations.roles is not None
        return targets.delegations.roles[name]

    def _keyid(self, delegator: str, name: str, index: int = 0) -> str:
        return self._delegation_role(delegator, name).keyids[index]

    def _set_signing_keys(
        self, delegator: str, name: str, signers: list[CryptoSigner]
    ) -> None:
        """Replace a delegation's signing keys and sign with all of them."""
        role = self._delegation_role(delegator, name)
        role.keyids.clear()
        if delegator == Targets.type:
            targets = self.sim.targets
        else:
            targets = self.sim.md_delegates[delegator].signed
        for signer in signers:
            targets.add_key(signer.public_key, name)
        self.sim.signers[name] = {
            signer.public_key.keyid: signer for signer in signers
        }

    def _add_signing_key(
        self, delegator: str, name: str, signer: CryptoSigner
    ) -> None:
        """Add a signing key to a delegation without changing existing keys."""
        if delegator == Targets.type:
            targets = self.sim.targets
        else:
            targets = self.sim.md_delegates[delegator].signed
        targets.add_key(signer.public_key, name)
        self.sim.add_signer(name, signer)

    def _init_updater(self, config: UpdaterConfig | None = None) -> Updater:
        with open(os.path.join(self.metadata_dir, "root.json"), "bw") as f:
            f.write(self.sim.signed_roots[0])
        return Updater(
            self.metadata_dir,
            "https://example.com/metadata/",
            self.targets_dir,
            "https://example.com/targets/",
            self.sim,
            config=config,
        )

    def _refresh(self, config: UpdaterConfig | None = None) -> Updater:
        updater = self._init_updater(config)
        updater.refresh()
        return updater

    # Argument and state validation

    def test_usage_example(self) -> None:
        """Run the documented usage example against a fresh simulator."""
        sim = RepositorySimulator()

        sim.add_delegation(
            "targets",
            DelegatedRole("A", [], 1, False, ["a/*"]),
            Targets(expires=sim.safe_expiry),
        )
        sim.add_delegation(
            "targets",
            DelegatedRole("B", [], 1, False, ["b/*"]),
            Targets(expires=sim.safe_expiry),
        )
        sim.add_target("A", b"data from A", "a/file")
        sim.add_target("B", b"data from B", "b/file")
        sim.targets.version += 1
        sim.update_snapshot()

        with open(os.path.join(self.metadata_dir, "root.json"), "wb") as f:
            f.write(sim.signed_roots[0])

        updater = Updater(
            self.metadata_dir,
            "https://example.com/metadata/",
            self.targets_dir,
            "https://example.com/targets/",
            fetcher=sim,
        )
        updater.refresh()

        delegations = sim.targets.delegations
        assert delegations is not None and delegations.roles is not None
        key_a = delegations.roles["A"].keyids[0]
        key_b = delegations.roles["B"].keyids[0]

        result = updater.audit_delegation_keys("a/file", [key_a, key_b])
        self.assertEqual(result[key_a], "missing")
        self.assertEqual(result[key_b], "same")

    def test_argument_validation(self) -> None:
        self._add_delegation("targets", "A")
        self._add_target("A", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        key = self._keyid("targets", "A")

        invalid_calls = [
            (None, [key]),
            (123, [key]),
            ("", [key]),
            ("target", None),
            ("target", key),
            ("target", ()),
            ("target", [""]),
            ("target", [None]),
            ("target", [1]),
            ("target", [key, key]),
            ("target", [f"key-{i}" for i in range(33)]),
        ]
        for target_path, keyids in invalid_calls:
            with self.subTest(target_path=target_path, keyids=keyids):
                self.assertRaises(
                    ValueError,
                    updater.audit_delegation_keys,
                    target_path,
                    keyids,
                )

        # Empty list is valid as long as the target exists without revocations
        self.assertDictEqual(updater.audit_delegation_keys("target", []), {})
        # Exactly 32 unique keyids is still accepted
        result = updater.audit_delegation_keys(
            "target", [f"key-{i}" for i in range(32)]
        )
        self.assertEqual(len(result), 32)

    def test_refresh_is_required(self) -> None:
        self._add_delegation("targets", "A")
        self._add_target("A", b"data", "target")
        self.sim.update_snapshot()
        updater = self._init_updater()
        key = self._keyid("targets", "A")

        with self.assertRaises(ValueError):
            updater.audit_delegation_keys("target", [key])

    def test_json_metadata_only(self) -> None:
        self._add_delegation("targets", "A")
        self._add_target("A", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        key = self._keyid("targets", "A")

        # The repository simulator serves JSON: switch the configuration to
        # the unsupported envelope type to check the guard.
        updater.config.envelope_type = EnvelopeType.SIMPLE
        with self.assertRaises(ValueError):
            updater.audit_delegation_keys("target", [key])

    def test_target_must_exist_without_revocations(self) -> None:
        self._add_delegation("targets", "A")
        self._add_target("A", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        key = self._keyid("targets", "A")

        with self.assertRaises(ValueError):
            updater.audit_delegation_keys("missing-target", [key])

    def _add_target(self, role: str, data: bytes, path: str) -> None:
        self.sim.add_target(role, data, path)

    # Result classification

    def test_same_missing_and_irrelevant_keys(self) -> None:
        self._add_delegation("targets", "A", ["a/*"])
        self._add_delegation("targets", "B", ["b/*"])
        self._add_target("A", b"data-a", "a/file")
        self._add_target("B", b"data-b", "b/file")
        self.sim.targets.version += 1
        self.sim.update_snapshot()
        updater = self._refresh()
        key_a = self._keyid("targets", "A")
        key_b = self._keyid("targets", "B")

        result = updater.audit_delegation_keys("a/file", [key_a, key_b])
        self.assertDictEqual(result, {key_a: "missing", key_b: "same"})

        result = updater.audit_delegation_keys("b/file", [key_a, key_b])
        self.assertDictEqual(result, {key_a: "same", key_b: "missing"})

        # A key that no delegation uses cannot change the lookup
        result = updater.audit_delegation_keys(
            "a/file", ["not-a-real-key", key_b]
        )
        self.assertDictEqual(result, {"not-a-real-key": "same", key_b: "same"})

    def test_changed_when_fallback_role_has_different_target(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_target("A", b"target from A", "target")
        self._add_target("B", b"a different target from B", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        key_a = self._keyid("targets", "A")
        key_b = self._keyid("targets", "B")

        baseline = updater.get_targetinfo("target")
        assert baseline is not None

        result = updater.audit_delegation_keys("target", [key_a, key_b])
        # Revoking A's key makes the lookup fall through to B: target changed
        self.assertEqual(result[key_a], "changed")
        self.assertEqual(result[key_b], "same")

    # Threshold and signature deduction

    def test_threshold_after_deduction(self) -> None:
        self._add_delegation("targets", "A", threshold=2)
        extra = CryptoSigner.generate_ed25519()
        self._add_signing_key("targets", "A", extra)
        self._add_target("A", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()

        key1, key2 = self._delegation_role("targets", "A").keyids
        self.assertEqual(len({key1, key2}), 2)

        # Both keys signed: revoking either one leaves 1/2 -> missing
        result = updater.audit_delegation_keys("target", [key1, key2])
        self.assertDictEqual(result, {key1: "missing", key2: "missing"})

        # An unrelated key does not affect the result
        result = updater.audit_delegation_keys("target", ["unrelated"])
        self.assertDictEqual(result, {"unrelated": "same"})

    def test_only_verified_signatures_are_deducted(self) -> None:
        self._add_delegation("targets", "A", threshold=1)
        signer = CryptoSigner.generate_ed25519()
        self._add_signing_key("targets", "A", signer)
        self._add_target("A", b"data", "target")
        self.sim.update_snapshot()

        # Only the original key signs the metadata, the new key is in the
        # delegation but has not signed it.
        extra_key = signer.public_key.keyid
        del self.sim.signers["A"][extra_key]
        updater = self._refresh()
        signing_key = self._keyid("targets", "A", 0)

        result = updater.audit_delegation_keys(
            "target", [signing_key, extra_key]
        )
        # The non-signing key is not a verified authorization signature
        self.assertDictEqual(
            result, {signing_key: "missing", extra_key: "same"}
        )

    # Traversal rules

    def test_invalidated_terminating_role_does_not_truncate(self) -> None:
        self._add_delegation("targets", "P")
        self._add_delegation("targets", "Q")
        self._add_delegation("P", "T", terminating=True)
        self._add_delegation("P", "R")
        self._add_target("T", b"target from T", "target")
        self._add_target("Q", b"a different target from Q", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        key_t = self._keyid("P", "T")

        # Without revocations T is found and terminates the lookup
        self.assertEqual(
            updater.audit_delegation_keys("target", ["unrelated"]),
            {"unrelated": "same"},
        )

        # T's delegation is invalidated: R is still checked and Q is found
        result = updater.audit_delegation_keys("target", [key_t])
        self.assertDictEqual(result, {key_t: "changed"})

    def test_diamond_role_is_judged_per_delegator(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_delegation("A", "C")
        self._add_delegation("B", "C")
        self._add_target("C", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        key_a = self._keyid("targets", "A")
        key_b = self._keyid("targets", "B")
        key_c_via_a = self._keyid("A", "C")
        key_c_via_b = self._keyid("B", "C")
        self.assertNotEqual(key_c_via_a, key_c_via_b)

        baseline = updater.get_targetinfo("target")
        assert baseline is not None

        # Revoking A's key still finds C through B
        result = updater.audit_delegation_keys("target", [key_a])
        self.assertDictEqual(result, {key_a: "same"})

        # C's delegation from A is invalidated, but the edge through B remains
        result = updater.audit_delegation_keys("target", [key_a, key_c_via_a])
        self.assertDictEqual(result, {key_a: "same", key_c_via_a: "same"})

        # Revoking both delegations to C hides it entirely
        result = updater.audit_delegation_keys("target", [key_b, key_c_via_b])
        self.assertDictEqual(result, {key_b: "same", key_c_via_b: "same"})

    def test_shared_delegation_key_hides_both_edges(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_delegation("A", "C")
        self._add_delegation("B", "C")
        # Use one shared key for both delegations to C
        shared = CryptoSigner.generate_ed25519()
        self._set_signing_keys("A", "C", [shared])
        self._set_signing_keys("B", "C", [shared])
        self._add_target("C", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()

        result = updater.audit_delegation_keys(
            "target", [shared.public_key.keyid]
        )
        self.assertDictEqual(result, {shared.public_key.keyid: "missing"})

    def test_cycle_is_skipped(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("A", "B")
        self._add_delegation("B", "A")
        self._add_target("B", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        key_b = self._keyid("A", "B")

        result = updater.audit_delegation_keys("target", [key_b])
        self.assertDictEqual(result, {key_b: "missing"})

    def test_max_delegations_budget_per_simulation(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_delegation("A", "C")
        self._add_target("C", b"target from C", "target")
        self._add_target("B", b"a different target from B", "target")
        self.sim.update_snapshot()
        config = UpdaterConfig()
        config.max_delegations = 2
        updater = self._refresh(config)
        key_a = self._keyid("targets", "A")
        key_b = self._keyid("targets", "B")
        key_c = self._keyid("A", "C")

        # Baseline: A (1) and C (2) are attempted, target found in C
        result = updater.audit_delegation_keys("target", [key_b])
        self.assertDictEqual(result, {key_b: "same"})

        # A is skipped, B (2) still fits in the budget: changed target
        result = updater.audit_delegation_keys("target", [key_a])
        self.assertDictEqual(result, {key_a: "changed"})

        # C consumes the second slot before failing, B is never attempted
        result = updater.audit_delegation_keys("target", [key_c])
        self.assertDictEqual(result, {key_c: "missing"})

    # Errors propagate like in a normal lookup

    def test_missing_metadata_raises_normal_error(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_target("B", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        # A is routed but its metadata is not part of the trusted snapshot
        del updater._trusted_set.snapshot.meta["A.json"]

        with self.assertRaises(RepositoryError):
            updater.audit_delegation_keys(
                "target", [self._keyid("targets", "B")]
            )

    def test_download_error_raises_normal_error(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_target("B", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        del self.sim.md_delegates["A"]

        with self.assertRaises(DownloadHTTPError):
            updater.audit_delegation_keys(
                "target", [self._keyid("targets", "B")]
            )

    def test_unsigned_metadata_raises_normal_error(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_target("B", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        self.sim.signers["A"].clear()

        with self.assertRaises(UnsignedMetadataError):
            updater.audit_delegation_keys(
                "target", [self._keyid("targets", "B")]
            )

    def test_bad_version_raises_normal_error(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_target("B", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        self.sim.md_delegates["A"].signed.version += 1

        with self.assertRaises(BadVersionNumberError):
            updater.audit_delegation_keys(
                "target", [self._keyid("targets", "B")]
            )

    def test_expired_metadata_raises_normal_error(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_target("B", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        self.sim.md_delegates["A"].signed.expires = dt.datetime.now(
            dt.timezone.utc
        ) - dt.timedelta(days=1)

        with self.assertRaises(ExpiredMetadataError):
            updater.audit_delegation_keys(
                "target", [self._keyid("targets", "B")]
            )

    def test_integrity_error_raises_normal_error(self) -> None:
        self.sim.compute_metafile_hashes_length = True
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_target("B", b"data", "target")
        self.sim.update_snapshot()
        # Publish hashes that no longer match the served metadata
        self.sim.add_target("A", b"new data", "new-target")
        updater = self._refresh()

        # The same download error a normal lookup would see
        with self.assertRaises(DownloadError):
            updater.audit_delegation_keys(
                "target", [self._keyid("targets", "B")]
            )

    # No side effects

    def test_audit_has_no_side_effects(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_delegation("A", "C")
        self._add_delegation("B", "C")
        self._add_target("C", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()

        def metadata_dir_state() -> dict[str, bytes]:
            state = {}
            for dirpath, _, filenames in os.walk(self.metadata_dir):
                for filename in filenames:
                    path = os.path.join(dirpath, filename)
                    with open(path, "rb") as f:
                        state[path] = f.read()
            return state

        before_files = metadata_dir_state()
        trusted_before = (
            updater._trusted_set.root,
            updater._trusted_set.timestamp,
            updater._trusted_set.snapshot,
            updater._trusted_set.targets,
            set(updater._trusted_set._trusted_set),
        )
        self.sim.fetch_tracker.targets.clear()

        result = updater.audit_delegation_keys(
            "target",
            [
                self._keyid("targets", "A"),
                self._keyid("targets", "B"),
                self._keyid("A", "C"),
            ],
        )
        self.assertEqual(set(result.values()), {"same"})

        # Disk cache and trusted metadata are untouched
        self.assertDictEqual(metadata_dir_state(), before_files)
        trusted_after = (
            updater._trusted_set.root,
            updater._trusted_set.timestamp,
            updater._trusted_set.snapshot,
            updater._trusted_set.targets,
            set(updater._trusted_set._trusted_set),
        )
        self.assertEqual(trusted_before, trusted_after)

        # No target files were downloaded
        self.assertListEqual(self.sim.fetch_tracker.targets, [])

        # Repeating the audit gives the same result
        self.assertDictEqual(
            updater.audit_delegation_keys(
                "target",
                [
                    self._keyid("targets", "A"),
                    self._keyid("targets", "B"),
                    self._keyid("A", "C"),
                ],
            ),
            result,
        )

    def test_metadata_downloaded_once_per_audit(self) -> None:
        self._add_delegation("targets", "A")
        self._add_delegation("targets", "B")
        self._add_delegation("A", "C")
        self._add_delegation("B", "C")
        self._add_delegation("B", "D")
        # C does not contain the target: it is visited via both A and B
        self._add_target("D", b"data", "target")
        self.sim.update_snapshot()
        updater = self._refresh()
        self.sim.fetch_tracker.metadata.clear()

        updater.audit_delegation_keys(
            "target",
            [self._keyid("targets", "A"), self._keyid("targets", "B")],
        )

        fetched_roles = [role for role, _ in self.sim.fetch_tracker.metadata]
        # C is reachable through two different delegators but downloaded once
        self.assertEqual(fetched_roles.count("C"), 1)
        self.assertEqual(fetched_roles.count("D"), 1)
        self.assertEqual(len(fetched_roles), len(set(fetched_roles)))


if __name__ == "__main__":
    utils.configure_test_logging(sys.argv)
    unittest.main()
