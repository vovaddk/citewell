# Release process for Aira firmware and cloud

## Branches and versions

`main` is always releasable. Versions follow the pattern YEAR.MONTH.PATCH, for example 2026.4.2. Firmware and cloud services are versioned separately.

## Release train

A cloud release leaves every Tuesday at 14:00 Kyiv time. Changes merged after Monday 18:00 wait for the next train. There are no releases between 20 December and 5 January.

## Checklist before a release

- All required checks on `main` are green.
- The changelog entry is reviewed by the product manager.
- Database migrations were tested on a copy of production data.
- The person on call has confirmed that no incident is open.

## Staged firmware rollout

New firmware goes to 1% of sensors on day one, 10% on day three and everyone on day seven. The rollout stops by itself when more than 0.5% of updated sensors fail to reconnect within one hour.

## Rolling back

Run `aira-deploy rollback --to <version>` to return the cloud to an earlier version. It takes about four minutes. Database migrations are never rolled back automatically: write a new forward migration instead. Firmware cannot be downgraded below 2025.9, because the bootloader changed.

## Hotfixes

A hotfix can leave at any time. It needs one reviewer and the approval of the incident commander, and it must be merged back to `main` the same day.

## Feature flags

Risky changes ship behind a flag that is off by default. A flag that has been fully on for 60 days must be removed from the code; the bot opens a ticket with the code FLAG-STALE for the owner.
