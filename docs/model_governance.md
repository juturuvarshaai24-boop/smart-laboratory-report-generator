# Local model governance workflow

The Governance page provides a local demonstration of model approval and
application-level deployment authorization. It reuses the SQLite database at
`reports/hydraulic/model_registry_audit.sqlite3`; it does not read or store
laboratory report contents.

## Approval flow

1. Select an existing registered hydraulic model version and submit a concise
   technical reason. The request is persisted as `pending`.
2. A reviewer may approve or reject a pending request and add comments. A
   requester cannot review their own request.
3. The approval request, its state, and the corresponding hash-chained event
   are written in one SQLite transaction. Invalid input, duplicate active
   requests, and invalid state transitions are rejected.
4. An application-level deployment-authorization decision is granted only
   when an approval exists and the registered version is `READY` with its
   expected artifacts available. Denials are also persisted and audited.

An authorization grant is only a local governance record. It does not deploy
anything, issue a deployment credential, change an MLflow alias, or affect the
artifact loaded by FastAPI.

## Identity and audit limitations

Authentication and role-based authorization are not implemented. The UI records
the operating-system account running Streamlit; that value is not a verified
identity. The page labels the workflow as a local single-user demonstration.
Because self-review is blocked, the same local account cannot approve its own
request. A separate, authenticated reviewer identity provider is required
before this can be used as an actual approval control.

New workflow events have unique UUID event IDs and include timestamp, actor,
action, model/version, reason/comments, linked approval or authorization IDs,
the previous event hash, and the current event hash. Registry promotion and
rollback actions continue to use their existing hash chain and are mirrored
into the governance event chain in the same SQLite transaction. Existing
pre-workflow registry events are displayed using a stable reference derived
from their legacy sequence and event hash.

Both chains detect changes to retained records and reordering. A local
administrator can still replace the database or remove a chain's final events;
there is no external anchor, centralized retention, or tamper-proof storage.
Back up the database and restrict filesystem access according to local policy.
The workflow does not claim enterprise security or legal compliance.

## Data privacy and responsible use

- Keep request reasons and comments technical. Do not enter credentials,
  unnecessary personal identifiers, patient details, or raw laboratory
  measurements; these fields are stored in the workspace SQLite database.
- Laboratory reports should include only personal information necessary for
  their scientific purpose. Governance actions are independent of report data.
- Review the repository model card and UCI dataset provenance. The hydraulic
  model is based on a single-rig benchmark and may not generalize to other rigs
  or operating populations.
- Treat predictions as decision support, not scientific confirmation or a
  diagnosis. A qualified human should review measurements, context, and model
  limitations before important decisions.
- There is no configured retention schedule, user-scoped storage, centralized
  backup, or enterprise access-control policy.

## Manual UI verification

1. Open **MLOps → Governance**. Confirm that the current actor is identified
   only as the local OS account and that the single-user limitation is visible.
2. Submit an approval request for a registered version. Confirm its status is
   `Pending` and a request event appears in the verified audit history.
3. Confirm the requester cannot approve their own request. A separate
   authenticated reviewer is not available in this local demonstration.
4. Exercise approval and rejection using separate reviewer identities only in
   an authorized test environment; verify the reviewer, timestamp, comments,
   event IDs, and hash links.
5. Request deployment authorization for a version without approval and confirm
   the decision is denied and recorded. For an approved, `READY` version,
   confirm a grant is recorded without any deployment or FastAPI change.
6. Confirm promotion/rollback events remain visible and both audit chains
   report verification status.
