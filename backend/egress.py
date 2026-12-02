"""Offline mode: nothing leaves the deployment's own network.

Two layers, both in-process, under the network-level control that belongs in
the deployment (an internal Docker network or a host firewall that denies
egress; see docs/OFFLINE.md):

1. ``check_offline_settings`` runs at startup and refuses to start when any
   configured endpoint (the model server, the basemap tiles) is not on a
   private address or an explicitly allowed host.
2. ``install_egress_guard`` adds a Python audit hook that raises
   ``PermissionError`` before any socket in this process connects to a public
   address, whichever library opens it. It cannot be removed once installed.

Allowed: loopback, RFC 1918 / ULA private ranges, link-local, and anything in
OFFLINE_ALLOWED_HOSTS (host names, IPs or CIDR blocks, e.g. a state data
centre's range).
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import sys
from collections.abc import Iterable
from urllib.parse import urlsplit

logger = logging.getLogger("vayuchat.egress")

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


class OfflineViolation(RuntimeError):
    """A setting would send data outside the deployment."""


def _is_internal(address: IPAddress) -> bool:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_unspecified
    )


class Allowlist:
    """Private ranges plus the configured hosts and networks."""

    def __init__(self, entries: Iterable[str] = ()) -> None:
        self.names: set[str] = set()
        self.networks: list[IPNetwork] = []
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            try:
                self.networks.append(ipaddress.ip_network(entry, strict=False))
            except ValueError:
                self.names.add(entry.casefold().rstrip("."))
        # Addresses of the allowed names, resolved once, so the audit hook
        # never has to do a DNS lookup of its own.
        for name in sorted(self.names):
            for address in _resolve(name):
                self.networks.append(ipaddress.ip_network(address))

    def allows_address(self, address: IPAddress) -> bool:
        if _is_internal(address):
            return True
        return any(address in network for network in self.networks)

    def allows_host(self, host: str) -> bool:
        """A host name or IP literal; names must resolve only to allowed addresses."""
        host = host.strip("[]").casefold().rstrip(".")
        if host in self.names:
            return True
        try:
            return self.allows_address(ipaddress.ip_address(host))
        except ValueError:
            pass
        addresses = _resolve(host)
        if not addresses:
            raise OfflineViolation(
                f"Cannot resolve {host!r} to check that it is on the private "
                "network. Start the model server first, or list the host in "
                "OFFLINE_ALLOWED_HOSTS."
            )
        return all(self.allows_address(address) for address in addresses)


def _resolve(host: str) -> list[IPAddress]:
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return []
    addresses = []
    for info in infos:
        try:
            addresses.append(ipaddress.ip_address(info[4][0].split("%")[0]))
        except ValueError:
            continue
    return addresses


def url_host(url: str) -> str:
    return urlsplit(url).hostname or ""


def check_offline_settings(settings) -> list[str]:
    """Raises OfflineViolation if offline mode is misconfigured; returns warnings."""
    allowlist = Allowlist(settings.offline_allowed_hosts)
    endpoints = {}
    if getattr(settings, "system_one_only", False):
        # No language model: the decision model is the only endpoint.
        if not settings.decision_router_url:
            raise OfflineViolation("SYSTEM_ONE_ONLY needs DECISION_ROUTER_URL.")
    else:
        if not settings.uses_local_llm:
            raise OfflineViolation("OFFLINE_MODE requires LLM_PROVIDER=local.")
        if not settings.local_llm_base_url or not settings.local_llm_model:
            raise OfflineViolation(
                "OFFLINE_MODE needs LOCAL_LLM_BASE_URL and LOCAL_LLM_MODEL."
            )
        endpoints["LOCAL_LLM_BASE_URL"] = settings.local_llm_base_url
    if settings.decision_router_enabled:
        endpoints["DECISION_ROUTER_URL"] = settings.decision_router_url
    # Tiles are fetched by the browser, not the server, but a public tile
    # host still learns which area every user is looking at.
    if settings.basemap_tile_url:
        endpoints["BASEMAP_TILE_URL"] = settings.basemap_tile_url
    if settings.basemap_label_url:
        endpoints["BASEMAP_LABEL_URL"] = settings.basemap_label_url
    for name, url in endpoints.items():
        host = url_host(url)
        if not host:
            raise OfflineViolation(f"{name} is not a URL: {url!r}")
        if not allowlist.allows_host(host):
            raise OfflineViolation(
                f"{name} points at {host}, which is not a private address. "
                "In offline mode every endpoint must be inside the "
                "deployment; add the host to OFFLINE_ALLOWED_HOSTS only if it "
                "is a government-controlled network."
            )
    warnings = []
    if settings.gemini_api_keys:
        warnings.append("GEMINI_API_KEYS is set but ignored in offline mode.")
    if settings.open_router_key:
        warnings.append("OPEN_ROUTER_KEY is set but ignored in offline mode.")
    if not settings.decision_router_enabled:
        warnings.append(
            "No decision router: every question is planned by the language "
            "model. Set DECISION_ROUTER=on and DECISION_ROUTER_URL to a local "
            "Decider server to use one."
        )
    return warnings


_INSTALLED: Allowlist | None = None


def connection_allowed(address: object, allowlist: Allowlist) -> bool:
    """Whether a socket.connect address is inside the deployment."""
    if not isinstance(address, tuple) or not address:
        return True  # AF_UNIX paths and other local families
    host = address[0]
    if not isinstance(host, str):
        return True
    try:
        return allowlist.allows_address(ipaddress.ip_address(host.split("%")[0]))
    except ValueError:
        # A host name: socket.connect resolves it itself, so check every
        # address it could reach.
        addresses = _resolve(host)
        return bool(addresses) and all(allowlist.allows_address(a) for a in addresses)


def install_egress_guard(allowed_hosts: Iterable[str] = ()) -> Allowlist:
    """Block this process from connecting to any public address. Idempotent."""
    global _INSTALLED
    if _INSTALLED is not None:
        return _INSTALLED
    allowlist = Allowlist(allowed_hosts)

    def hook(event: str, args: tuple) -> None:
        if event == "socket.connect" and len(args) >= 2:
            if not connection_allowed(args[1], allowlist):
                raise PermissionError(
                    f"VayuChat offline mode blocked an outbound connection to {args[1]!r}."
                )

    sys.addaudithook(hook)
    _INSTALLED = allowlist
    logger.info("Offline egress guard installed")
    return allowlist
