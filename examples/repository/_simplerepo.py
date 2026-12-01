# Copyright 2021-2022 python-tuf contributors
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Simple example of using the repository library to build a repository"""

from __future__ import annotations

import copy
import json
import logging
import threading
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from securesystemslib.signer import CryptoSigner, Key, Signer

from tuf.api.exceptions import (
    ConcurrentEditError,
    RepositoryError,
)
from tuf.api.metadata import (
    DelegatedRole,
    Delegations,
    Metadata,
    MetaFile,
    Root,
    RootVerificationResult,
    Signed,
    Snapshot,
    TargetFile,
    Targets,
    Timestamp,
    VerificationResult,
)
from tuf.api.serialization.json import JSONSerializer
from tuf.repository import Repository

logger = logging.getLogger(__name__)

_signed_init = {
    Root.type: Root,
    Snapshot.type: Snapshot,
    Targets.type: Targets,
    Timestamp.type: Timestamp,
}


class SimpleRepository(Repository):
    """Very simple in-memory repository implementation

    This repository keeps the metadata for all versions of all roles in memory.
    It also keeps all target content in memory.

    Publishing is based on optimistic concurrency control: an edit is always
    based on the version that was published when the edit was opened (version
    0 for a role that has never been published). A successful publish always
    creates exactly base version + 1. If another commit has advanced the role
    by the time the edit is closed, ``ConcurrentEditError`` is raised and no
    version number is consumed: the caller can reopen the role and reapply the
    changes.

    Signing and signature verification happen outside of any lock, so readers
    and other roles can keep working while a role is being signed. The role
    history, the current version index and the corresponding
    ``targets_infos``/``snapshot_info`` are updated together in a single
    critical section: each successful publish is visible as a whole.


    Attributes:
        role_cache: Every historical metadata version of every role in this
            repository. Keys are role names and values are lists of Metadata
        signer_cache: All signers available to the repository. Keys are role
            names, values are lists of signers
        target_cache: All target files served by the repository. Keys are
            target paths and values are file contents as bytes.
    """

    expiry_period = timedelta(days=1)

    def __init__(self) -> None:
        # all versions of all metadata
        self.role_cache: dict[str, list[Metadata]] = defaultdict(list)
        # the exact signed bytes of every published metadata version
        self._role_bytes: dict[str, list[bytes]] = defaultdict(list)
        # all current keys
        self.signer_cache: dict[str, list[Signer]] = defaultdict(list)
        # all target content
        self.target_cache: dict[str, bytes] = {}
        # version cache for snapshot and all targets, updated on publish.
        # The 'defaultdict(lambda: ...)' trick allows publishing to easily
        # modify the version without always creating a new MetaFile
        self._snapshot_info = MetaFile(1)
        self._targets_infos: dict[str, MetaFile] = defaultdict(
            lambda: MetaFile(1)
        )

        # One lock per role serializes commits to that role's history. The
        # index lock guards the shared indexes and the lock lookup itself.
        # Locks are only held for short critical sections, never while
        # signing, so readers never wait on a signer.
        self._role_locks: dict[str, threading.Lock] = {}
        self._index_lock = threading.Lock()

        # setup a basic repository, generate signing key per top-level role
        with self.edit_root() as root:
            for role in ["root", "timestamp", "snapshot", "targets"]:
                signer = CryptoSigner.generate_ecdsa()
                self.signer_cache[role].append(signer)
                root.add_key(signer.public_key, role)

        for role in ["timestamp", "snapshot", "targets"]:
            with self.edit(role):
                pass

    @property
    def targets_infos(self) -> dict[str, MetaFile]:
        # Return a consistent snapshot of the index: do_snapshot() iterates
        # the returned dict while other threads may publish new targets.
        with self._index_lock:
            return copy.deepcopy(self._targets_infos)

    @property
    def snapshot_info(self) -> MetaFile:
        with self._index_lock:
            return copy.deepcopy(self._snapshot_info)

    def _lock_for(self, role: str) -> threading.Lock:
        """Return the lock serializing commits to one role's history"""
        with self._index_lock:
            try:
                return self._role_locks[role]
            except KeyError:
                lock = threading.Lock()
                self._role_locks[role] = lock
                return lock

    def _published_version(self, role: str) -> int:
        """Current published version of role (0 if it was never published)"""
        with self._index_lock:
            return len(self.role_cache[role])

    @staticmethod
    def _set_base_version(md: Metadata, base_version: int) -> None:
        """Record the published version a draft is based on"""
        md._base_version = base_version  # noqa: SLF001

    @staticmethod
    def _get_base_version(md: Metadata) -> int:
        """Return the published version a draft is based on"""
        try:
            return md._base_version  # noqa: SLF001
        except AttributeError:
            raise RuntimeError("metadata was not created with open()") from None

    def _get_verification_result(
        self, role: str, md: Metadata
    ) -> VerificationResult | RootVerificationResult:
        """Verify roles metadata using the existing repository metadata"""
        if role == Root.type:
            assert isinstance(md.signed, Root)
            # md already carries the new version number: verify against the
            # previously published root, which is the one the draft was based
            # on (None when the very first root is published)
            base_version = self._get_base_version(md)
            if base_version == 0:
                previous = None
            else:
                previous = self.role_cache[Root.type][base_version - 1].signed
                assert isinstance(previous, Root)
            return md.signed.get_root_verification_result(
                previous, md.signed_bytes, md.signatures
            )
        if role in [Timestamp.type, Snapshot.type, Targets.type]:
            delegator: Signed = self.root()
        else:
            delegator = self.targets()
        return delegator.get_verification_result(
            role, md.signed_bytes, md.signatures
        )

    def open(self, role: str) -> Metadata:
        """Return current Metadata for role from 'storage'
        (or create a new one)

        The returned draft is a private copy based on the currently
        published version. The base version is recorded on the draft so that
        close() can reject the publish if another commit advanced the role in
        the meantime.
        """

        lock = self._lock_for(role)
        with lock:
            if role not in self.role_cache:
                signed_init = _signed_init.get(role, Targets)
                md = Metadata(signed_init())

                # no published version yet: the first publish creates v1
                base_version = 0
            else:
                # return a private copy of latest metadata from storage
                md = copy.deepcopy(self.role_cache[role][-1])
                base_version = md.signed.version

        # open() is the only way to create a draft that can be published via
        # close(); the attribute carries the optimistic-concurrency base
        self._set_base_version(md, base_version)
        return md

    def close(self, role: str, md: Metadata) -> None:
        """Publish a draft of role metadata

        The draft is published as base version + 1, where the base version is
        the one that was published when open() created the draft (0 for a role
        that had never been published). Signing and verification happen before
        any state is touched: failing them neither writes history nor consumes
        a version number. If another commit advanced the role while the draft
        was open, ConcurrentEditError is raised and nothing is stored.
        """
        base_version = self._get_base_version(md)

        new_version = base_version + 1
        md.signed.version = new_version
        md.signed.expires = datetime.now(timezone.utc) + self.expiry_period

        # Sign and verify outside the lock: a slow or blocking signer must not
        # hide published versions from readers or block other roles.
        md.signatures.clear()
        for signer in self.signer_cache[role]:
            md.sign(signer, append=True)

        # Double check that we only write verified metadata
        vr = self._get_verification_result(role, md)
        if not vr:
            raise ValueError(f"Role {role} failed to verify")
        keyids = [keyid[:7] for keyid in vr.signed]
        verify_str = f"verified with keys [{', '.join(keyids)}]"
        logger.debug("Role %s v%d: %s", role, new_version, verify_str)

        data = md.to_bytes(JSONSerializer())

        lock = self._lock_for(role)
        with lock:
            # Only base version + 1 can be published: if someone else already
            # committed, the draft is stale and must not overwrite history.
            current = self._published_version(role)
            if current != base_version:
                raise ConcurrentEditError(
                    f"Role {role} was at v{base_version} when edited but is "
                    f"v{current} now"
                )

            # History, current version and indexes become visible together.
            # Store copies and the exact bytes: mutating or closing the draft
            # again must not affect the already published version.
            with self._index_lock:
                self.role_cache[role].append(copy.deepcopy(md))
                self._role_bytes[role].append(data)
                if role == "snapshot":
                    self._snapshot_info.version = new_version
                elif role not in ["root", "timestamp"]:
                    self._targets_infos[f"{role}.json"].version = new_version

    def metadata_bytes(
        self, role: str, version: int | None = None
    ) -> bytes | None:
        """Return the signed metadata bytes of a published role version.

        Args:
            role: Role name.
            version: Positive version number to read. If omitted or ``None``,
                the latest published version is returned.

        Returns:
            The exact bytes that were published for the role version, or
            ``None`` if the role or version has never been published.

        Raises:
            ValueError: ``version`` is not ``None`` or a positive integer.
                Booleans are rejected even though ``bool`` is a subclass of
                ``int``.
        """
        if version is not None:
            if isinstance(version, bool) or not isinstance(version, int):
                raise ValueError("version must be None or a positive integer")
            if version < 1:
                raise ValueError("version must be a positive integer")

        with self._index_lock:
            versions = self._role_bytes.get(role)
            if not versions:
                return None
            if version is None:
                return versions[-1]
            if version > len(versions):
                return None
            return versions[version - 1]

    def add_target(self, path: str, content: str) -> None:
        """Add a target to top-level targets metadata"""
        data = bytes(content, "utf-8")

        # add content to cache for serving to clients
        self.target_cache[path] = data

        # add a target in the targets metadata
        with self.edit_targets() as targets:
            targets.targets[path] = TargetFile.from_data(path, data)

        # update snapshot, timestamp
        self.do_snapshot()
        self.do_timestamp()

    def submit_delegation(self, rolename: str, data: bytes) -> bool:
        """Add a delegation to a (offline signed) delegated targets metadata"""
        try:
            logger.debug("Processing new delegation to role %s", rolename)
            keyid, keydict = next(iter(json.loads(data).items()))
            key = Key.from_dict(keyid, keydict)

            # add delegation and key
            role = DelegatedRole(rolename, [], 1, True, [f"{rolename}/*"])
            with self.edit_targets() as targets:
                if targets.delegations is None:
                    targets.delegations = Delegations({}, {})
                if targets.delegations.roles is None:
                    targets.delegations.roles = {}
                targets.delegations.roles[rolename] = role
                targets.add_key(key, rolename)

        except (RepositoryError, json.JSONDecodeError) as e:
            logger.info("Failed to add delegation for %s: %s", rolename, e)
            return False

        # update snapshot, timestamp
        self.do_snapshot()
        self.do_timestamp()

        return True

    def submit_role(self, role: str, data: bytes) -> bool:
        """Add a new version of a delegated roles metadata

        Offline-signed delegated metadata shares the same version history as
        locally edited roles: the submitted version must be exactly the
        current published version + 1 (version 1 for a role that has not been
        published yet). If two publishes race for the same version, the first
        commit wins and the conflicting offline import returns False.
        """
        try:
            logger.debug("Processing new version for role %s", role)
            if role in ["root", "snapshot", "timestamp", "targets"]:
                raise ValueError("Only delegated targets are accepted")

            md = Metadata.from_bytes(data)
            for targetpath in md.signed.targets:
                if not targetpath.startswith(f"{role}/"):
                    raise ValueError(f"targets allowed under {role}/ only")

            base_version = self._published_version(role)
            if md.signed.version != base_version + 1:
                raise ValueError(f"Invalid version {md.signed.version}")

        except (RepositoryError, ValueError) as e:
            logger.info("Failed to add new version for %s: %s", role, e)
            return False

        # Check that we only write verified metadata
        vr = self._get_verification_result(role, md)
        if not vr:
            logger.info("Role %s failed to verify", role)
            return False

        keyids = [keyid[:7] for keyid in vr.signed]
        verify_str = f"verified with keys [{', '.join(keyids)}]"
        logger.debug("Role %s v%d: %s", role, md.signed.version, verify_str)

        lock = self._lock_for(role)
        with lock:
            # First commit for this version wins: a concurrent local edit or
            # another import may have advanced the role while we verified.
            current = self._published_version(role)
            if current != base_version:
                logger.info(
                    "Role %s version conflict: expected v%d, found v%d",
                    role,
                    base_version + 1,
                    current + 1,
                )
                return False

            # Checks passed: Add new delegated role version. Keep the exact
            # submitted bytes as the published bytes of this version and store
            # a private copy so later drafts cannot mutate history.
            with self._index_lock:
                self.role_cache[role].append(copy.deepcopy(md))
                self._role_bytes[role].append(data)
                self._targets_infos[f"{role}.json"].version = md.signed.version

        # To keep it simple, target content is generated from targetpath
        for targetpath in md.signed.targets:
            self.target_cache[targetpath] = bytes(f"{targetpath}", "utf-8")

        # update snapshot, timestamp
        self.do_snapshot()
        self.do_timestamp()

        return True
