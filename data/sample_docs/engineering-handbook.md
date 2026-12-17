# Northwind Robotics — Engineering Handbook

## Code review

Every change to the main branch needs a pull request with at least one approving review.
Changes to safety-critical firmware need two approvals, one of them from the firmware safety team.
Reviewers should respond within one working day.

## Deployments

Services are deployed to Kubernetes (AKS) through GitHub Actions. Production deployments happen Monday to Thursday, 09:00–16:00 UK time.
Deploy freezes apply from 20 December to 3 January.
Every deployment must be rollback-able with a single command: `helm rollback`.

## On-call

Engineers join the on-call rota after their first 3 months. Shifts are one week long, starting Monday at 10:00.
On-call engineers receive a £300 weekly allowance and must acknowledge pages within 15 minutes.

## Incident response

Severity 1 incidents (customer robots offline) require an incident commander and a status page update within 30 minutes.
Every Sev 1 and Sev 2 incident gets a blameless post-mortem within 5 working days.
