# Copyright 2020, New York University and the TUF contributors
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Client update workflow implementation.

The ``Updater`` class provides an implementation of the
`TUF client workflow
<https://theupdateframework.github.io/specification/latest/#detailed-client-workflow>`_.
``Updater`` provides an API to query available targets and to download them in a
secure manner: All downloaded files are verified by signed metadata.

High-level description of ``Updater`` functionality:
  * Initializing an ``Updater`` loads and validates the trusted local root
    metadata: This root metadata is used as the source of trust for all other
    metadata. Updater should always be initialized with the ``bootstrap``
    argument: if this is not possible, it can be initialized from cache only.
  * ``refresh()`` can optionally be called to update and load all top-level
    metadata as described in the specification, using both locally cached
    metadata and metadata downloaded from the remote repository. If refresh is
    not done explicitly, it will happen automatically during the first target
    info lookup.
  * ``Updater`` can be used to download targets. For each target:

      * ``Updater.get_targetinfo()`` is first used to find information about a
        specific target. This will load new targets metadata as needed (from
        local cache or remote repository).
      * ``Updater.find_cached_target()`` can optionally be used to check if a
        target file is already locally cached.
      * ``Updater.download_target()`` downloads a target file and ensures it is
        verified correct by the metadata.

Note that applications using ``Updater`` should be 'single instance'
applications: running multiple instances that use the same cache directories at
the same time is not supported.

A simple example of using the Updater to implement a Python TUF client that
downloads target files is available in `examples/client
<https://github.com/theupdateframework/python-tuf/tree/develop/examples/client>`_.

Notes on how Updater uses HTTP by default:
  * urllib3 is the HTTP library
  * Typically all requests are retried by urllib3 three times (in cases where
    this seems useful)
  * Operating system certificate store is used for TLS, in other words
    ``certifi`` is not used as the certificate source
  * Proxy use can be configured with ``https_proxy`` and other similar
    environment variables

All of the HTTP decisions can be changed with ``fetcher`` argument:
Custom ``FetcherInterface`` implementations are possible. The alternative
``RequestsFetcher`` implementation is also provided (although deprecated).
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib import parse

from tuf.api import exceptions
from tuf.api.metadata import (
    Metadata,
    Root,
    Snapshot,
    TargetFile,
    Targets,
    Timestamp,
)
from tuf.ngclient._internal.trusted_metadata_set import TrustedMetadataSet
from tuf.ngclient.config import EnvelopeType, UpdaterConfig
from tuf.ngclient.urllib3_fetcher import Urllib3Fetcher

if TYPE_CHECKING:
    from collections.abc import Iterable

    from securesystemslib.signer import Signature

    from tuf.api.metadata import VerificationResult
    from tuf.ngclient.fetcher import FetcherInterface

logger = logging.getLogger(__name__)

_AUDIT_MAX_KEYIDS = 32


@dataclass
class _AuditRoleData:
    """Delegated role metadata loaded during an audit (never persisted)."""

    targets: Targets
    signed_bytes: bytes
    signatures: dict[str, Signature]


class _AuditCache:
    """Caches that are shared by all simulations of a single audit.

    The caches guarantee that a role is downloaded at most once and that a
    signature is verified at most once per delegation edge and candidate
    metadata during the audit.
    """

    def __init__(self) -> None:
        # role name -> metadata loaded from local cache, None if unusable
        self.local: dict[str, _AuditRoleData | None] = {}
        # role name -> metadata downloaded from the repository
        self.remote: dict[str, _AuditRoleData] = {}
        # (role name, delegator name) -> {signed bytes: verification result}
        self.verifications: dict[
            tuple[str, str], dict[bytes, VerificationResult]
        ] = {}


class Updater:
    """Creates a new ``Updater`` instance and loads trusted root metadata.

    Args:
        metadata_dir: Local metadata directory. Directory must be
            writable and it must contain a trusted root.json file
        metadata_base_url: Base URL for all remote metadata downloads
        target_dir: Local targets directory. Directory must be writable. It
            will be used as the default target download directory by
            ``find_cached_target()`` and ``download_target()``
        target_base_url: ``Optional``; Default base URL for all remote target
            downloads. Can be individually set in ``download_target()``
        fetcher: ``Optional``; ``FetcherInterface`` implementation used to
            download both metadata and targets. Default is ``Urllib3Fetcher``
        config: ``Optional``; ``UpdaterConfig`` could be used to setup common
            configuration options.
        bootstrap: ``Optional``; initial root metadata. A bootstrap root should
            always be provided. If it is not, the current root.json in the
            metadata cache is used as the initial root.

    Raises:
        OSError: Local root.json cannot be read
        RepositoryError: Local root.json is invalid
    """

    def __init__(
        self,
        metadata_dir: str,
        metadata_base_url: str,
        target_dir: str | None = None,
        target_base_url: str | None = None,
        fetcher: FetcherInterface | None = None,
        config: UpdaterConfig | None = None,
        bootstrap: bytes | None = None,
    ):
        self._dir = metadata_dir
        self._metadata_base_url = _ensure_trailing_slash(metadata_base_url)
        self.target_dir = target_dir
        if target_base_url is None:
            self._target_base_url = None
        else:
            self._target_base_url = _ensure_trailing_slash(target_base_url)

        self.config = config or UpdaterConfig()
        if fetcher is not None:
            self._fetcher = fetcher
        else:
            self._fetcher = Urllib3Fetcher(
                app_user_agent=self.config.app_user_agent
            )
        supported_envelopes = [EnvelopeType.METADATA, EnvelopeType.SIMPLE]
        if self.config.envelope_type not in supported_envelopes:
            raise ValueError(
                f"config: envelope_type must be one of {supported_envelopes}, "
                f"got '{self.config.envelope_type}'"
            )

        if not bootstrap:
            # if no root was provided, use the cached non-versioned root.json
            bootstrap = self._load_local_metadata(Root.type)

        # Load the initial root, make sure it's cached
        self._trusted_set = TrustedMetadataSet(
            bootstrap, self.config.envelope_type
        )
        self._persist_root(self._trusted_set.root.version, bootstrap)
        self._update_root_symlink()

    def refresh(self) -> None:
        """Refresh top-level metadata.

        Downloads, verifies, and loads metadata for the top-level roles in the
        specified order (root -> timestamp -> snapshot -> targets) implementing
        all the checks required in the TUF client workflow.

        A ``refresh()`` can be done only once during the lifetime of an Updater.
        If ``refresh()`` has not been explicitly called before the first
        ``get_targetinfo()`` call, it will be done implicitly at that time.

        The metadata for delegated roles is not updated by ``refresh()``:
        that happens on demand during ``get_targetinfo()``. However, if the
        repository uses `consistent_snapshot
        <https://theupdateframework.github.io/specification/latest/#consistent-snapshots>`_,
        then all metadata downloaded by the Updater will use the same consistent
        repository state.

        Raises:
            OSError: New metadata could not be written to disk
            RepositoryError: Metadata failed to verify in some way
            DownloadError: Download of a metadata file failed in some way
        """

        self._load_root()
        self._load_timestamp()
        self._load_snapshot()
        self._load_targets(Targets.type, Root.type)

    def _generate_target_file_path(self, targetinfo: TargetFile) -> str:
        if self.target_dir is None:
            raise ValueError("target_dir must be set if filepath is not given")

        # Use URL encoded target path as filename
        filename = parse.quote(targetinfo.path, "")
        return os.path.join(self.target_dir, filename)

    def get_targetinfo(self, target_path: str) -> TargetFile | None:
        """Return ``TargetFile`` instance with information for ``target_path``.

        The return value can be used as an argument to
        ``download_target()`` and ``find_cached_target()``.

        If ``refresh()`` has not been called before calling
        ``get_targetinfo()``, the refresh will be done implicitly.

        As a side-effect this method downloads all the additional (delegated
        targets) metadata it needs to return the target information.

        Args:
            target_path: `path-relative-URL string
                <https://url.spec.whatwg.org/#path-relative-url-string>`_
                that uniquely identifies the target within the repository.

        Raises:
            OSError: New metadata could not be written to disk
            RepositoryError: Metadata failed to verify in some way
            DownloadError: Download of a metadata file failed in some way

        Returns:
            ``TargetFile`` instance or ``None``.
        """

        if Targets.type not in self._trusted_set:
            self.refresh()
        return self._preorder_depth_first_walk(target_path)

    def audit_delegation_keys(
        self, target_path: str, keyids: list[str]
    ) -> dict[str, str]:
        """Audit finding ``target_path`` if delegated signing keys are revoked.

        For each keyid in ``keyids`` a separate simulation is run: the key is
        removed from every delegation that lists it as a signing key. Delegated
        metadata that was already verified with that key has the verified
        signature removed, and is re-verified against the original threshold.
        Metadata that no longer meets its threshold (or is no longer reachable
        at all) cannot participate in the target lookup.

        The lookup otherwise follows the same path matching, delegation order,
        terminating role and cycle rules as ``get_targetinfo()``. A delegation
        edge that can no longer be taken is simply skipped instead of cutting
        the search short, and a role reachable through a new delegator is
        treated as a new edge. Only JSON metadata is supported.

        The results compare the target found in a revocation simulation to the
        target found without any revocations:

        * ``"missing"``: no target with ``target_path`` is found
        * ``"same"``: target is found with identical length and hashes
        * ``"changed"``: target is found but length or hashes differ

        ``refresh()`` must have been called successfully before this method. A
        fresh set of ``max_delegations`` delegation edges is available for the
        baseline and for each simulation. The audit never modifies the local
        metadata cache, the trusted metadata of this ``Updater`` instance, or
        downloads target files.

        Args:
            target_path: `path-relative-URL string
                <https://url.spec.whatwg.org/#path-relative-url-string>`_
                that uniquely identifies the target within the repository.
            keyids: Delegated signing key identifiers to audit. At most 32
                unique non-empty strings.

        Raises:
            ValueError: ``refresh()`` has not been successfully called, the
                arguments are invalid, the metadata format is not supported, or
                no target is found without revocations.
            RepositoryError: Metadata required for the audit is missing, or
                fails signature, version, expiry or integrity verification. The
                concrete exception is the same one a normal target lookup
                raises for the same metadata.
            DownloadError: Download of a metadata file failed in some way.

        Returns:
            Dictionary mapping each keyid to ``"same"``, ``"missing"`` or
            ``"changed"``.
        """
        if Targets.type not in self._trusted_set:
            raise ValueError("refresh() must be called before auditing")
        self._validate_audit_args(target_path, keyids)
        if self.config.envelope_type is not EnvelopeType.METADATA:
            raise ValueError("Only JSON metadata is supported")

        cache = _AuditCache()

        baseline = self._audit_lookup(target_path, None, cache)
        if baseline is None:
            raise ValueError(
                f"Target {target_path!r} is not found without revocations"
            )

        result: dict[str, str] = {}
        for keyid in keyids:
            target = self._audit_lookup(target_path, keyid, cache)
            result[keyid] = _audit_classify(baseline, target)

        return result

    @staticmethod
    def _validate_audit_args(target_path: str, keyids: list[str]) -> None:
        """Validate ``audit_delegation_keys()`` arguments."""
        if not isinstance(target_path, str) or not target_path:
            raise ValueError("target_path must be a non-empty string")

        if not isinstance(keyids, list):
            raise ValueError("keyids must be a list of strings")
        if len(keyids) > _AUDIT_MAX_KEYIDS:
            raise ValueError(
                f"At most {_AUDIT_MAX_KEYIDS} keyids can be audited"
            )
        for keyid in keyids:
            if not isinstance(keyid, str) or not keyid:
                raise ValueError("keyids must be non-empty strings")
        if len(set(keyids)) != len(keyids):
            raise ValueError("keyids must not contain duplicates")

    def find_cached_target(
        self,
        targetinfo: TargetFile,
        filepath: str | None = None,
    ) -> str | None:
        """Check whether a local file is an up to date target.

        Args:
            targetinfo: ``TargetFile`` from ``get_targetinfo()``.
            filepath: Local path to file. If ``None``, a file path is
                generated based on ``target_dir`` constructor argument.

        Raises:
            ValueError: Incorrect arguments

        Returns:
            Local file path if the file is an up to date target file.
            ``None`` if file is not found or it is not up to date.
        """

        if filepath is None:
            filepath = self._generate_target_file_path(targetinfo)

        try:
            with open(filepath, "rb") as target_file:
                targetinfo.verify_length_and_hashes(target_file)
            return filepath
        except (OSError, exceptions.LengthOrHashMismatchError):
            return None

    def download_target(
        self,
        targetinfo: TargetFile,
        filepath: str | None = None,
        target_base_url: str | None = None,
    ) -> str:
        """Download the target file specified by ``targetinfo``.

        Args:
            targetinfo: ``TargetFile`` from ``get_targetinfo()``.
            filepath: Local path to download into. If ``None``, the file is
                downloaded into directory defined by ``target_dir`` constructor
                argument using a generated filename. If file already exists,
                it is overwritten.
            target_base_url: Base URL used to form the final target
                download URL. Default is the value provided in ``Updater()``

        Raises:
            ValueError: Invalid arguments
            DownloadError: Download of the target file failed in some way
            RepositoryError: Downloaded target failed to be verified in some way
            OSError: Failed to write target to file

        Returns:
            Local path to downloaded file
        """

        if filepath is None:
            filepath = self._generate_target_file_path(targetinfo)
        Path(filepath).parent.mkdir(exist_ok=True, parents=True)

        if target_base_url is None:
            if self._target_base_url is None:
                raise ValueError(
                    "target_base_url must be set in either "
                    "download_target() or constructor"
                )

            target_base_url = self._target_base_url
        else:
            target_base_url = _ensure_trailing_slash(target_base_url)

        target_filepath = targetinfo.path
        consistent_snapshot = self._trusted_set.root.consistent_snapshot
        if consistent_snapshot and self.config.prefix_targets_with_hash:
            hashes = list(targetinfo.hashes.values())
            dirname, sep, basename = target_filepath.rpartition("/")
            target_filepath = f"{dirname}{sep}{hashes[0]}.{basename}"
        full_url = f"{target_base_url}{target_filepath}"

        with self._fetcher.download_file(
            full_url, targetinfo.length
        ) as target_file:
            targetinfo.verify_length_and_hashes(target_file)

            target_file.seek(0)
            with open(filepath, "wb") as destination_file:
                shutil.copyfileobj(target_file, destination_file)

        logger.debug("Downloaded target %s", targetinfo.path)
        return filepath

    def _download_metadata(
        self, rolename: str, length: int, version: int | None = None
    ) -> bytes:
        """Download a metadata file and return it as bytes."""
        encoded_name = parse.quote(rolename, "")
        if version is None:
            url = f"{self._metadata_base_url}{encoded_name}.json"
        else:
            url = f"{self._metadata_base_url}{version}.{encoded_name}.json"
        return self._fetcher.download_bytes(url, length)

    def _load_local_metadata(self, rolename: str) -> bytes:
        encoded_name = parse.quote(rolename, "")
        with open(os.path.join(self._dir, f"{encoded_name}.json"), "rb") as f:
            return f.read()

    def _persist_metadata(self, rolename: str, data: bytes) -> None:
        """Write metadata to disk atomically to avoid data loss.

        Use a filename _not_ prefixed with version (e.g. "timestamp.json")
        . Encode the rolename to avoid issues with e.g. path separators
        """

        encoded_name = parse.quote(rolename, "")
        filename = os.path.join(self._dir, f"{encoded_name}.json")
        self._persist_file(filename, data)

    def _persist_root(self, version: int, data: bytes) -> None:
        """Write root metadata to disk atomically to avoid data loss.

        The metadata is stored with version prefix (e.g.
        "root_history/1.root.json").
        """
        rootdir = Path(self._dir, "root_history")
        rootdir.mkdir(exist_ok=True, parents=True)
        self._persist_file(str(rootdir / f"{version}.root.json"), data)

    def _persist_file(self, filename: str, data: bytes) -> None:
        """Write a file to disk atomically to avoid data loss."""
        temp_file_name = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=self._dir, delete=False
            ) as temp_file:
                temp_file_name = temp_file.name
                temp_file.write(data)
            os.replace(temp_file.name, filename)
        except OSError as e:
            # remove tempfile if we managed to create one,
            # then let the exception happen
            if temp_file_name is not None:
                with contextlib.suppress(FileNotFoundError):
                    os.remove(temp_file_name)
            raise e

    def _update_root_symlink(self) -> None:
        """Symlink root.json to current trusted root version in root_history/"""
        linkname = os.path.join(self._dir, "root.json")
        version = self._trusted_set.root.version
        current = os.path.join("root_history", f"{version}.root.json")
        with contextlib.suppress(FileNotFoundError):
            os.remove(linkname)
        os.symlink(current, linkname)

    def _load_root(self) -> None:
        """Load root metadata.

        Sequentially load newer root metadata versions. First try to load from
        local cache and if that does not work, from the remote repository.

        If metadata is loaded from remote repository, store it in local cache.
        """

        # Update the root role
        lower_bound = self._trusted_set.root.version + 1
        upper_bound = lower_bound + self.config.max_root_rotations

        try:
            for next_version in range(lower_bound, upper_bound):
                # look for next_version in local cache
                try:
                    root_path = os.path.join(
                        self._dir, "root_history", f"{next_version}.root.json"
                    )
                    with open(root_path, "rb") as f:
                        self._trusted_set.update_root(f.read())
                    continue
                except (OSError, exceptions.RepositoryError) as e:
                    # this root did not exist locally or is invalid
                    logger.debug("Local root is not valid: %s", e)

                # next_version was not found locally, try remote
                try:
                    data = self._download_metadata(
                        Root.type,
                        self.config.root_max_length,
                        next_version,
                    )
                    self._trusted_set.update_root(data)
                    self._persist_root(next_version, data)

                except exceptions.DownloadHTTPError as exception:
                    if exception.status_code not in {403, 404}:
                        raise
                    # 404/403 means current root is newest available
                    break
        finally:
            # Make sure the non-versioned root.json links to current version
            self._update_root_symlink()

    def _load_timestamp(self) -> None:
        """Load local and remote timestamp metadata."""
        try:
            data = self._load_local_metadata(Timestamp.type)
            self._trusted_set.update_timestamp(data)
        except (OSError, exceptions.RepositoryError) as e:
            # Local timestamp does not exist or is invalid
            logger.debug("Local timestamp not valid as final: %s", e)

        # Load from remote (whether local load succeeded or not)
        data = self._download_metadata(
            Timestamp.type, self.config.timestamp_max_length
        )
        try:
            self._trusted_set.update_timestamp(data)
        except exceptions.EqualVersionNumberError:
            # If the new timestamp version is the same as current, discard the
            # new timestamp. This is normal and it shouldn't raise any error.
            return

        self._persist_metadata(Timestamp.type, data)

    def _load_snapshot(self) -> None:
        """Load local (and if needed remote) snapshot metadata."""
        try:
            data = self._load_local_metadata(Snapshot.type)
            self._trusted_set.update_snapshot(data, trusted=True)
            logger.debug("Local snapshot is valid: not downloading new one")
        except (OSError, exceptions.RepositoryError) as e:
            # Local snapshot does not exist or is invalid: update from remote
            logger.debug("Local snapshot not valid as final: %s", e)

            snapshot_meta = self._trusted_set.timestamp.snapshot_meta
            length = snapshot_meta.length or self.config.snapshot_max_length
            version = None
            if self._trusted_set.root.consistent_snapshot:
                version = snapshot_meta.version

            data = self._download_metadata(Snapshot.type, length, version)
            self._trusted_set.update_snapshot(data)
            self._persist_metadata(Snapshot.type, data)

    def _load_targets(self, role: str, parent_role: str) -> Targets:
        """Load local (and if needed remote) metadata for ``role``."""

        # Avoid loading 'role' more than once during "get_targetinfo"
        if role in self._trusted_set:
            return cast(Targets, self._trusted_set[role])

        try:
            data = self._load_local_metadata(role)
            delegated_targets = self._trusted_set.update_delegated_targets(
                data, role, parent_role
            )
            logger.debug("Local %s is valid: not downloading new one", role)
            return delegated_targets
        except (OSError, exceptions.RepositoryError) as e:
            # Local 'role' does not exist or is invalid: update from remote
            logger.debug("Failed to load local %s: %s", role, e)

            snapshot = self._trusted_set.snapshot
            metainfo = snapshot.meta.get(f"{role}.json")
            if metainfo is None:
                raise exceptions.RepositoryError(
                    f"Role {role} was delegated but is not part of snapshot"
                ) from None

            length = metainfo.length or self.config.targets_max_length
            version = None
            if self._trusted_set.root.consistent_snapshot:
                version = metainfo.version

            data = self._download_metadata(role, length, version)
            delegated_targets = self._trusted_set.update_delegated_targets(
                data, role, parent_role
            )
            self._persist_metadata(role, data)

            return delegated_targets

    def _preorder_depth_first_walk(
        self, target_filepath: str
    ) -> TargetFile | None:
        """
        Interrogates the tree of target delegations in order of appearance
        (which implicitly order trustworthiness), and returns the matching
        target found in the most trusted role.
        """

        # List of delegations to be interrogated. A (role, parent role) pair
        # is needed to load and verify the delegated targets metadata.
        delegations_to_visit = [(Targets.type, Root.type)]
        visited_role_names: set[str] = set()

        # Preorder depth-first traversal of the graph of target delegations.
        while (
            len(visited_role_names) <= self.config.max_delegations
            and len(delegations_to_visit) > 0
        ):
            # Pop the role name from the top of the stack.
            role_name, parent_role = delegations_to_visit.pop(-1)

            # Skip any visited current role to prevent cycles.
            if role_name in visited_role_names:
                logger.debug("Skipping visited current role %s", role_name)
                continue

            # The metadata for 'role_name' must be downloaded/updated before
            # its targets, delegations, and child roles can be inspected.
            targets = self._load_targets(role_name, parent_role)

            target = targets.targets.get(target_filepath)

            if target is not None:
                logger.debug("Found target in current role %s", role_name)
                return target

            # After preorder check, add current role to set of visited roles.
            visited_role_names.add(role_name)

            if targets.delegations is not None:
                child_roles_to_visit = []
                # NOTE: This may be a slow operation if there are many
                # delegated roles.
                for (
                    child_name,
                    terminating,
                ) in targets.delegations.route_for_target(target_filepath):
                    logger.debug("Adding child role %s", child_name)
                    child_roles_to_visit.append((child_name, role_name))
                    if terminating:
                        logger.debug("Not backtracking to other roles")
                        delegations_to_visit = []
                        break
                # Push 'child_roles_to_visit' in reverse order of appearance
                # onto 'delegations_to_visit'.  Roles are popped from the end of
                # the list.
                child_roles_to_visit.reverse()
                delegations_to_visit.extend(child_roles_to_visit)

        if len(delegations_to_visit) > 0:
            logger.debug(
                "%d roles left to visit, but allowed at most %d delegations",
                len(delegations_to_visit),
                self.config.max_delegations,
            )

        # If this point is reached then target is not found, return None
        return None

    def _audit_lookup(
        self,
        target_path: str,
        revoked_keyid: str | None,
        cache: _AuditCache,
    ) -> TargetFile | None:
        """Run one revocation simulation of the target lookup.

        ``revoked_keyid`` is the key simulated as revoked (``None`` for the
        baseline lookup). All metadata comes from ``cache`` or from the same
        trusted snapshot the normal lookup uses: nothing is written to disk or
        to the trusted metadata set.
        """

        # Delegation edges still to be interrogated: delegated role, its
        # delegator name and metadata, the roles on the current delegation
        # chain and whether the delegation is terminating.
        edges_to_visit: list[
            tuple[str, str, Root | Targets, tuple[str, ...], bool]
        ] = [(Targets.type, Root.type, self._trusted_set.root, (), False)]
        # Number of non-top-level edges that have actually been attempted
        attempts = 0

        while edges_to_visit:
            role_name, parent_role, parent, ancestors, terminating = (
                edges_to_visit.pop()
            )

            # A role that is already on the current chain is skipped. The edge
            # still terminates the lookup if the delegation is terminating:
            # it was not invalidated by the revocation.
            if role_name in ancestors:
                logger.debug("Skipping visited current role %s", role_name)
                if terminating:
                    logger.debug("Not backtracking to other roles")
                    edges_to_visit.clear()
                continue

            if role_name == Targets.type:
                targets = self._trusted_set.targets
            else:
                # Each attempted non-top-level edge consumes one of the
                # max_delegations slots of this simulation.
                if attempts >= self.config.max_delegations:
                    logger.debug(
                        "Allowed at most %d delegations",
                        self.config.max_delegations,
                    )
                    break
                attempts += 1
                delegated = self._audit_role_targets(
                    role_name, parent_role, parent, revoked_keyid, cache
                )
                # The delegation was invalidated by the revocation: skip the
                # edge without truncating backtracking.
                if delegated is None:
                    continue
                targets = delegated

            target = targets.targets.get(target_path)
            if target is not None:
                logger.debug("Found target in current role %s", role_name)
                return target

            # A usable terminating delegation truncates backtracking, but its
            # own children are still visited.
            if terminating:
                logger.debug("Not backtracking to other roles")
                edges_to_visit.clear()

            edges_to_visit.extend(
                self._audit_child_edges(
                    targets, role_name, ancestors, target_path, revoked_keyid
                )
            )

        return None

    def _audit_role_targets(
        self,
        role_name: str,
        parent_role: str,
        parent: Root | Targets,
        revoked_keyid: str | None,
        cache: _AuditCache,
    ) -> Targets | None:
        """Return role targets, or ``None`` if it does not participate.

        The role does not participate if the revoked key was one of its
        verified authorization signatures and the remaining signatures no
        longer reach the original threshold.
        """
        targets, result = self._audit_verify_edge(
            role_name, parent_role, parent, cache
        )
        if (
            revoked_keyid is not None
            and revoked_keyid in result.signed
            and len(result.signed) - 1 < result.threshold
        ):
            logger.debug("Skipping %s: revoked key was required", role_name)
            return None

        return targets

    def _audit_child_edges(
        self,
        targets: Targets,
        role_name: str,
        ancestors: tuple[str, ...],
        target_path: str,
        revoked_keyid: str | None,
    ) -> list[tuple[str, str, Root | Targets, tuple[str, ...], bool]]:
        """Return the (reversed) child delegation edges to push on the stack."""
        if targets.delegations is None:
            return []

        chain = (*ancestors, role_name)
        child_edges: list[
            tuple[str, str, Root | Targets, tuple[str, ...], bool]
        ] = []
        routes: Iterable[tuple[str, bool]]
        if revoked_keyid is None:
            # Without revocations the original routing rules apply: roles
            # after the first matching terminating delegation are not visited
            # at all.
            routes = targets.delegations.route_for_target(target_path)
        else:
            # All matching roles are queued: a terminating delegation
            # invalidated by the revocation must not truncate the search for
            # the roles that follow it. Whether it terminates is decided when
            # the child is visited.
            routes = targets.delegations.get_roles_for_target(target_path)

        for child_name, child_terminating in routes:
            logger.debug("Adding child role %s", child_name)
            child_edges.append(
                (child_name, role_name, targets, chain, child_terminating)
            )
            if child_terminating and revoked_keyid is None:
                logger.debug("Not backtracking to other roles")
                break

        child_edges.reverse()
        return child_edges

    def _audit_verify_edge(
        self,
        role_name: str,
        parent_role: str,
        parent: Root | Targets,
        cache: _AuditCache,
    ) -> tuple[Targets, VerificationResult]:
        """Load and verify delegated metadata for one delegation edge.

        The trusted metadata set is not touched: metadata is read from the
        local cache and, if that does not verify, downloaded from the
        repository (once per role) exactly like a normal lookup would.
        """
        local = self._audit_local_data(role_name, cache)
        if local is not None:
            try:
                result = self._audit_verification(
                    role_name, parent_role, parent, local, cache
                )
                if not result.verified:
                    raise exceptions.UnsignedMetadataError(
                        f"{role_name} was signed by "
                        f"{len(result.signed)}/{result.threshold} keys"
                    )
                self._audit_check_version_and_expiry(role_name, local.targets)
            except exceptions.RepositoryError as e:
                logger.debug("Local %s is not valid: %s", role_name, e)
            else:
                return local.targets, result

        remote = self._audit_remote_data(role_name, cache)
        result = self._audit_verification(
            role_name, parent_role, parent, remote, cache
        )
        if not result.verified:
            raise exceptions.UnsignedMetadataError(
                f"{role_name} was signed by "
                f"{len(result.signed)}/{result.threshold} keys"
            )
        self._audit_check_version_and_expiry(role_name, remote.targets)
        return remote.targets, result

    def _audit_check_version_and_expiry(
        self, role_name: str, targets: Targets
    ) -> None:
        """Check delegated role version and expiry like a normal lookup."""
        metainfo = self._trusted_set.snapshot.meta[f"{role_name}.json"]
        if targets.version != metainfo.version:
            raise exceptions.BadVersionNumberError(
                f"Expected {role_name} v{metainfo.version}, "
                f"got v{targets.version}."
            )
        if targets.is_expired(self._trusted_set.reference_time):
            raise exceptions.ExpiredMetadataError(f"New {role_name} is expired")

    def _audit_local_data(
        self, role_name: str, cache: _AuditCache
    ) -> _AuditRoleData | None:
        """Return validated local metadata for ``role_name`` without saving."""
        if role_name in cache.local:
            return cache.local[role_name]

        try:
            raw = self._load_local_metadata(role_name)
            data: _AuditRoleData | None = self._audit_deserialize(
                role_name, raw
            )
        except (OSError, exceptions.RepositoryError) as e:
            logger.debug("Failed to load local %s: %s", role_name, e)
            data = None

        cache.local[role_name] = data
        return data

    def _audit_remote_data(
        self, role_name: str, cache: _AuditCache
    ) -> _AuditRoleData:
        """Download and validate metadata for ``role_name`` at most once."""
        if role_name not in cache.remote:
            # Repository errors raise here and are not cached: they abort the
            # audit, just like they abort a normal lookup.
            cache.remote[role_name] = self._audit_download(role_name)
        return cache.remote[role_name]

    def _audit_download(self, role_name: str) -> _AuditRoleData:
        """Download and validate a delegated role, like ``_load_targets()``."""
        metainfo = self._trusted_set.snapshot.meta.get(f"{role_name}.json")
        if metainfo is None:
            raise exceptions.RepositoryError(
                f"Role {role_name} was delegated but is not part of snapshot"
            )

        length = metainfo.length or self.config.targets_max_length
        version = None
        if self._trusted_set.root.consistent_snapshot:
            version = metainfo.version

        raw = self._download_metadata(role_name, length, version)
        return self._audit_deserialize(role_name, raw)

    def _audit_deserialize(self, role_name: str, raw: bytes) -> _AuditRoleData:
        """Deserialize role metadata and check its snapshot hashes."""
        metainfo = self._trusted_set.snapshot.meta.get(f"{role_name}.json")
        if metainfo is None:
            raise exceptions.RepositoryError(
                f"Snapshot does not contain information for '{role_name}'"
            )
        metainfo.verify_length_and_hashes(raw)

        md = Metadata.from_bytes(raw)
        if md.signed.type != Targets.type:
            raise exceptions.RepositoryError(
                f"Expected '{Targets.type}', got '{md.signed.type}'"
            )

        return _AuditRoleData(
            cast("Targets", md.signed), md.signed_bytes, md.signatures
        )

    def _audit_verification(
        self,
        role_name: str,
        parent_role: str,
        parent: Root | Targets,
        data: _AuditRoleData,
        cache: _AuditCache,
    ) -> VerificationResult:
        """Return signature verification result for one delegation edge.

        Results are cached per edge and metadata source so that each signature
        on a metadata document is verified at most once for the same edge.
        """
        edge_results = cache.verifications.setdefault(
            (role_name, parent_role), {}
        )
        result = edge_results.get(data.signed_bytes)
        if result is None:
            result = parent.get_verification_result(
                role_name, data.signed_bytes, data.signatures
            )
            edge_results[data.signed_bytes] = result
        return result


def _audit_classify(baseline: TargetFile, target: TargetFile | None) -> str:
    """Compare a simulation result against the baseline target."""
    if target is None:
        return "missing"
    if target.length == baseline.length and target.hashes == baseline.hashes:
        return "same"
    return "changed"


def _ensure_trailing_slash(url: str) -> str:
    """Return url guaranteed to end in a slash."""
    return url if url.endswith("/") else f"{url}/"
