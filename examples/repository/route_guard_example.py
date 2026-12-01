# Copyright 2026 python-tuf contributors
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protected snapshot publishing example.

This example demonstrates how to publish a new snapshot while making sure that
the top-level targets delegations only change inside a planned set of target
paths. Even target paths that do not (yet) contain any target file are taken
into account.

The ``route_guard`` argument of ``Repository.do_snapshot()`` accepts a tuple
of ``(before, allowed_paths)``:

* ``before`` is the ``Delegations`` object of the previously published
  top-level targets role, or ``None`` if the role had no delegations.
* ``allowed_paths`` is a tuple of glob path patterns. Routing changes whose
  witness path matches one of these patterns are expected and allowed.

If the current delegations route any target path differently outside the
allowed area, ``do_snapshot()`` raises ``RoutingChangeError`` (the shortest
witness path is available in the exception's ``path`` attribute) and no new
snapshot is written, even when ``force=True``.

Only explicit ``paths`` delegations can be compared:
``path_hash_prefixes`` and ``succinct_roles`` raise ``ValueError``.

Run the example to see both an accepted and a rejected publishing attempt:

    python3 route_guard_example.py
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone

from securesystemslib.signer import CryptoSigner, Signer

from tuf.api.exceptions import RoutingChangeError
from tuf.api.metadata import (
    DelegatedRole,
    Delegations,
    Metadata,
    MetaFile,
    Root,
    Snapshot,
    Targets,
    Timestamp,
)
from tuf.repository import Repository

_SIGNED_INIT = {
    Root.type: Root,
    Snapshot.type: Snapshot,
    Targets.type: Targets,
    Timestamp.type: Timestamp,
}


class InMemoryRepository(Repository):
    """A minimal in-memory repository used by the example."""

    expiry_period = timedelta(days=1)

    def __init__(self) -> None:
        self.role_cache: dict[str, list[Metadata]] = defaultdict(list)
        self.signer_cache: dict[str, list[Signer]] = defaultdict(list)
        self._snapshot_info = MetaFile(1)
        self._targets_infos: dict[str, MetaFile] = defaultdict(
            lambda: MetaFile(1)
        )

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
        return self._targets_infos

    @property
    def snapshot_info(self) -> MetaFile:
        return self._snapshot_info

    def open(self, role: str) -> Metadata:
        if role not in self.role_cache:
            signed_init = _SIGNED_INIT.get(role, Targets)
            md = Metadata(signed_init())
            md.signed.version = 0
            return md
        # Return a copy so callers cannot mutate stored metadata directly.
        return self._copy(role)

    def _copy(self, role: str) -> Metadata:
        from copy import deepcopy

        return deepcopy(self.role_cache[role][-1])

    def close(self, role: str, md: Metadata) -> None:
        md.signed.version += 1
        md.signed.expires = datetime.now(timezone.utc) + self.expiry_period
        md.signatures.clear()
        for signer in self.signer_cache[role]:
            md.sign(signer, append=True)

        self.role_cache[role].append(md)
        if role == "snapshot":
            self._snapshot_info.version = md.signed.version
        elif role not in ["root", "timestamp"]:
            self._targets_infos[f"{role}.json"].version = md.signed.version


def publish_with_route_guard(
    repo: Repository,
    before: Delegations | None,
    allowed_paths: tuple[str, ...],
    new_role: DelegatedRole,
    signer: CryptoSigner,
) -> bool:
    """Try to publish a snapshot protected by a routing guard.

    Returns ``True`` when the snapshot was created and ``False`` when the
    guard rejected the change.
    """
    with repo.edit_targets() as targets:
        if targets.delegations is None:
            targets.delegations = Delegations({}, {})
        targets.delegations.roles[new_role.name] = new_role
        targets.add_key(signer.public_key, new_role.name)

    try:
        created, _removed = repo.do_snapshot(
            force=True,
            route_guard=(before, allowed_paths),
        )
    except RoutingChangeError as error:
        print(
            f"  Refusing to publish: routing changed outside the allowed "
            f"area at {error.path!r}; no snapshot was written."
        )
        return False

    if created:
        repo.do_timestamp()
    print("  Snapshot published.")
    return True


def main() -> None:
    # 1. A change fully inside the planned area is accepted.
    repo = InMemoryRepository()
    print("Planned change inside 'projects/*':")
    signer = CryptoSigner.generate_ecdsa()
    role = DelegatedRole("projects", [], 1, True, ["projects/*"])
    publish_with_route_guard(repo, None, ("projects/*",), role, signer)

    # 2. A change outside the allowed area is rejected and nothing is written.
    repo = InMemoryRepository()
    print("Unplanned change outside 'projects/*':")
    signer = CryptoSigner.generate_ecdsa()
    role = DelegatedRole("admin", [], 1, True, ["admin/*"])
    snapshots_before = len(repo.role_cache["snapshot"])
    published = publish_with_route_guard(
        repo, None, ("projects/*",), role, signer
    )
    assert not published
    assert len(repo.role_cache["snapshot"]) == snapshots_before


if __name__ == "__main__":
    main()
