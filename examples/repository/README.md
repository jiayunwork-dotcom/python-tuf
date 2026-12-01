# TUF Repository Application Example

:warning: This example uses the repository module which is not considered
part of the python-tuf stable API quite yet.

This TUF Repository Application Example has the following features:
- Initializes a completely new repository on startup
- Stores everything (metadata, targets, signing keys) in-memory
- Serves metadata and targets on localhost (default port 8001)
- Simulates a live repository by automatically adding a new target
  file every 10 seconds.
- Exposes a small API for the [uploader tool example](../uploader/). API POST endpoints are:
  - `/api/role/<ROLE>`: For uploading new delegated targets metadata. Payload
    is new version of ROLEs metadata
  - `/api/delegation/<ROLE>`: For modifying or creating a delegation for ROLE.
    Payload is a dict with one keyid:Key pair

### Usage

```console
./repo
```
Your repository is now running and is accessible on localhost, See e.g.
http://127.0.0.1:8001/metadata/1.root.json. The
[client example](../client/README.md) uses this address by default.

### Publishing with a routing guard

Before publishing an update you may want to confirm that the top-level
targets delegations only change inside a planned set of target paths,
including paths that do not yet contain any target file. Pass
`route_guard=(before, allowed_paths)` to `Repository.do_snapshot()`: an
out-of-scope routing change raises `RoutingChangeError` (with the shortest
witness path in its `path` attribute) and no snapshot is written, even with
`force=True`.

```python
from tuf.api.exceptions import RoutingChangeError

before = repo.targets().delegations  # previously published delegations
try:
    repo.do_snapshot(route_guard=(before, ("projects/*",)))
except RoutingChangeError as error:
    print(f"unexpected routing change at {error.path}")
```

`route_guard_example.py` contains a complete, runnable example that shows both
an accepted and a rejected publishing attempt.
