"""Block network access while Cardinal reads a person's library.

Runtime commands (index, excluded, include, ...) must never talk to the network.
`no_network()` replaces the socket entry points with versions that raise, and sets
the Hugging Face offline flags so transformers never tries to reach the Hub.
Unix-domain sockets stay allowed: Python and torch use them for local IPC.
`cardinal setup` is the only command that runs without this guard.

`cardinal serve` runs under `no_network(loopback_listener=True)`: it may create an
internet socket only to listen on 127.0.0.1 (or ::1). Binding any other address,
connecting anywhere and name lookups still raise, so serve can answer the user's
browser on this machine and nothing else.
"""

import contextlib
import os
import socket

_NETWORK_FAMILIES = {socket.AF_INET, socket.AF_INET6}
LOOPBACK_HOSTS = {"127.0.0.1", "::1"}

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


class NetworkBlockedError(RuntimeError):
    pass


def _blocked(*args, **kwargs):
    raise NetworkBlockedError("Cardinal does not use the network at runtime")


class _GuardedSocket(socket.socket):
    def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
        # family=-1 means "default", which is AF_INET.
        if fileno is None and (family == -1 or family in _NETWORK_FAMILIES):
            raise NetworkBlockedError("Cardinal does not use the network at runtime")
        super().__init__(family, type, proto, fileno)

    def connect(self, address):
        if self.family in _NETWORK_FAMILIES:
            _blocked()
        return super().connect(address)

    def connect_ex(self, address):
        if self.family in _NETWORK_FAMILIES:
            _blocked()
        return super().connect_ex(address)


class _LoopbackListenerSocket(_GuardedSocket):
    """For `cardinal serve`: internet sockets may exist, but only bind to loopback."""

    def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
        # Skip _GuardedSocket's family check; bind() below does the checking.
        super(_GuardedSocket, self).__init__(family, type, proto, fileno)

    def bind(self, address):
        if self.family in _NETWORK_FAMILIES and address[0] not in LOOPBACK_HOSTS:
            _blocked()
        return super().bind(address)


# Name lookups can reach a DNS server, so they are blocked too.
_BLOCKED_FUNCTIONS = ("create_connection", "getaddrinfo", "gethostbyname",
                      "gethostbyname_ex", "gethostbyaddr")


@contextlib.contextmanager
def no_network(loopback_listener: bool = False):
    saved = {name: getattr(socket, name) for name in ("socket", *_BLOCKED_FUNCTIONS)}
    saved_env = {key: os.environ.get(key) for key in OFFLINE_ENV}
    socket.socket = _LoopbackListenerSocket if loopback_listener else _GuardedSocket
    for name in _BLOCKED_FUNCTIONS:
        setattr(socket, name, _blocked)
    os.environ.update(OFFLINE_ENV)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(socket, name, value)
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
