# Security

## Reporting status

**GitHub private vulnerability reporting is pending activation and operator verification for this repository.** This document does not assert that private reporting is currently available.

Intended private reporting page: [GPUfy / gpufy-worker security advisory form](https://github.com/GPUFY-RobinHood/gpufy-worker/security/advisories/new). Once the maintainer has enabled and tested the channel, open the repository's **Security → Advisories → Report a vulnerability** form. Only submit sensitive information after confirming that GitHub is presenting a private reporting form, not a public issue.

If the button/form is unavailable, do not open a public issue with exploit details. Wait for the maintainer to establish a verified private channel. No unverified security email, bounty or response SLA is advertised.

## What to include

Describe the affected public component/version, impact and a minimal local reproduction. Keep real worker tokens, enrollment codes, wallet keys, production data and personal hardware identifiers out of the report. Do not test against production, other people's machines or real funds without separate authorization.

## Protocol limitations

GPUfy is experimental; an independent security audit has not been completed. Compute verification does not prove physical GPU identity or ownership. A single operator currently signs verifier evidence; there is no verifier quorum. HARDWARE_ATTESTED is unavailable. Hardware/platform coverage and assurance profiles are limited.

Compute mining and GPUFY reward earning are live on Robinhood Chain Mainnet (chain ID 4663). Public reward claims open only after on-chain activation; current status is shown at https://gpufy.xyz/mining. Legacy virtual mining is disabled. Keep dependencies current, check the network and deployed addresses, and review any transaction before signing. Source availability, regression tests and a mainnet deployment are not security certification.

## Maintainer activation

An administrator must open **Settings → Security and quality → Advanced Security → Private vulnerability reporting → Enable**, then verify the repository's Security → Advisories page exposes **Report a vulnerability** and opens a private form. Configure Security alerts notifications and test authorized receipt privately before marking this policy active. Menu labels can vary; follow the [official GitHub instructions](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/configure-vulnerability-reporting/configure-for-a-repository).
