"""Lua scripts run by their SHA1 digest (``EVALSHA``), loaded on demand.

A Lua script runs atomically in Redis: no other command runs between its reads and its
writes. That is what makes a read-check-write such as "take a token if one is left"
safe across every gateway instance at once.

``EVAL`` would send the whole source on every call. Instead Redis caches scripts by
digest, and each call sends only the 40-character digest. The cache is per server and
is lost on a restart, a failover or ``SCRIPT FLUSH``, so a call can fail with
``NOSCRIPT``; we then ``SCRIPT LOAD`` the source and call again, once.

Nothing is loaded at startup: the gateway must start while Redis is down, and a Redis
that restarts later would have forgotten the script anyway.
"""

import hashlib
from collections.abc import Sequence
from importlib.resources import files

from redis.asyncio import Redis
from redis.exceptions import NoScriptError

ScriptArg = str | int | float | bytes


class LuaScript:
    def __init__(self, name: str, source: str) -> None:
        self.name = name
        self.source = source
        # Redis names a script by the SHA1 of its source, so we can compute it locally
        # and never need a round-trip just to learn it. SHA1 here is an identifier.
        self.sha = hashlib.sha1(source.encode(), usedforsecurity=False).hexdigest()

    @classmethod
    def from_package(cls, package: str, name: str) -> "LuaScript":
        """The script ``lua/{name}.lua`` shipped inside ``package``."""
        source = files(package).joinpath("lua", f"{name}.lua").read_text(encoding="utf-8")
        return cls(name, source)

    def __repr__(self) -> str:
        return f"LuaScript(name={self.name!r}, sha={self.sha[:12]!r})"

    async def __call__(
        self, client: Redis, keys: Sequence[str] = (), args: Sequence[ScriptArg] = ()
    ) -> object:
        """Run the script with ``KEYS`` and ``ARGV``; return what it returns.

        Errors the script raises (``redis.call`` on a wrong type, ``error()``) come back
        as ``redis.exceptions.ResponseError``.
        """
        try:
            return await client.evalsha(self.sha, len(keys), *keys, *args)
        except NoScriptError:
            await client.script_load(self.source)
            return await client.evalsha(self.sha, len(keys), *keys, *args)
