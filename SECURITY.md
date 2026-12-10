<!--
SPDX-FileCopyrightText: 2026 Elio Severo Junior and contributors

SPDX-License-Identifier: MIT OR Apache-2.0
-->

# Security (Top level page)

## Vulnerability reporting (security issues)

If you find a significant vulnerability, or evidence of one,
please report it privately. Do not open a public issue for it.

The preferred channel is GitHub private vulnerability reporting, which is
enabled on this repository: open the
[new advisory form](https://github.com/platform-cortex/rusticide/security/advisories/new),
or go to the
[repository's security tab](https://github.com/platform-cortex/rusticide/security)
and click "Report a vulnerability". GitHub documents the
[mechanism for privately reporting a vulnerability](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing/privately-reporting-a-security-vulnerability#privately-reporting-a-security-vulnerability).

If you can't use GitHub,
please email the security contacts to let them know you have such
information, and we'll tell you the next steps.
For now, the security contacts are:
Elio Severo Junior <elioseverojunior@gmail.com> and
Elio Severo Junior <elio@elio.eti.br>.

If you report via email,
please use an email system (like Gmail) that supports
hop-to-hop (transport) encryption.
The preferred approach is an email system that uses
Mail Transfer Agent Strict Transport Security (MTA-STS), as this
always uses TLS to authenticate destinations and encrypts contents.
If you can't do that, use STARTTLS.
Your email client should use encryption to communicate with
your email system (i.e., if you use a web-based email client then use HTTPS,
and if you use email client software then configure it to use encryption).
Hop-to-hop encryption isn't as strong as end-to-end encryption,
but we've decided that it's strong enough for this purpose
and it's much easier to get everyone to use it.

We will gladly give credit to anyone who reports a vulnerability
so that we can fix it.
If you want to remain anonymous or pseudonymous instead,
please let us know that; we will gladly respect your wishes.

We gladly welcome patches to fix such vulnerabilities!
See [CONTRIBUTING.md](CONTRIBUTING.md) for information
about contributions.

## Response time

We aim to send a first response to every vulnerability report within
14 days of receiving it, through the channel you used. That response
acknowledges the report and says what happens next; fixing the issue may
take longer, and we will keep you informed until it is resolved.

## Security requirements and security assurance case

For a description in more detail about the security requirements
of this system, and the security assurance case that explains
why we think this system is adequately secure, see our
[architecture notes](docs/plan/2026-08-21-rusticide-framework-design.md) and [contributing guidelines](CONTRIBUTING.md).
