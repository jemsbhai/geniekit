"""The token check of a server: who may reach it over HTTP, and with which scopes.

Over HTTP a server is a resource server in the terms of OAuth: every request carries an access token, and the
server takes a request only with a token that it can check. It issues no token and signs no one in. This
module checks one token, and the part of the server that serves over HTTP asks it for every request. Over
standard input and output no token is checked.

A token is a signed JSON Web Token. The check holds it to the three settings of the operator: the token names
the issuer, it was issued for the address of this server, and its signature is that of a key in the key set
of the issuer. It also has to say when it ends, and that time must not have passed. Signatures are
asymmetric only, so the server holds public keys and no secret: a token that is signed with a shared secret,
or not signed at all, is refused whatever it says.

The key set is a JSON Web Key Set, read from a file when the check is made, or from an https address when the
first token comes. A token names its key by the key id in its header. What a token is allowed to do is told
by its scopes, which are the names in :data:`SCOPES`.

A token that is refused is refused without a reason: the answer is None, nothing of the token is logged, and
no error leaves the check, whatever a token holds. One thing is told to the operator, in the log of the
server: that the key set could not be fetched from its address, since no token is taken until it can be.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path

import jwt
from anyio import to_thread
from mcp.server.auth.provider import AccessToken

from .settings import Settings

__all__ = ["ALGORITHMS", "NOT_FETCHED", "READ", "SCOPES", "TABLES", "WRITE", "Verifier"]

logger = logging.getLogger(__name__)

#: The scopes of the server. A token needs the first to reach the server at all. The second is for the tool
#: that asks for a table, which enters a release in a ledger, and the third for the tools that write files.
READ = "geniekit:read"
TABLES = "geniekit:tables"
WRITE = "geniekit:write"
SCOPES = (READ, TABLES, WRITE)

#: The signature algorithms that a token may name, each with the type of key that it takes. All of them are
#: asymmetric. An algorithm that is not here is refused, among them every one with a shared secret.
ALGORITHMS = {
    "RS256": "RSA",
    "RS384": "RSA",
    "RS512": "RSA",
    "PS256": "RSA",
    "PS384": "RSA",
    "PS512": "RSA",
    "ES256": "EC",
    "ES384": "EC",
    "ES512": "EC",
    "EdDSA": "OKP",
}

#: What the log of a server says where the key set of the issuer could not be fetched, with its address.
NOT_FETCHED = (
    "The key set of the issuer could not be fetched from %s. No token can be checked without it, so every "
    "request is refused until it can be fetched."
)

# the claims that a token has to carry: when it ends, who issued it, and for whom
_REQUIRED = ("exp", "iss", "aud")

# the claims that name the client of a token, in the order in which they are looked at
_CLIENT = ("client_id", "azp", "sub")


def _key_set(path: Path) -> dict[str, jwt.PyJWK]:
    """The keys of a key set in a file, each under its key id.

    The file is a JSON Web Key Set. A key for encryption is passed over, and so is a key that the package
    cannot read. A set that holds a private key or a shared secret is refused, since the server is to hold
    no secret, and so is a set without a key that a token could name. What is refused raises a ValueError.
    """
    words = f"the key set of the issuer, {path},"
    try:
        held = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"{words} cannot be read as JSON") from None
    listed = held.get("keys") if isinstance(held, Mapping) else None
    if not isinstance(listed, list):
        raise ValueError(f"{words} is no JSON Web Key Set: it has no list of keys")
    found: dict[str, jwt.PyJWK] = {}
    for entry in listed:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("kty") == "oct" or "d" in entry:
            raise ValueError(
                f"{words} holds a private key or a shared secret, and the server is to hold none"
            )
        name = entry.get("kid")
        if entry.get("kty") not in ALGORITHMS.values() or entry.get("use", "sig") != "sig":
            continue
        if not isinstance(name, str) or not name:
            continue
        try:
            key = jwt.PyJWK.from_dict(dict(entry))
        except (jwt.PyJWTError, TypeError, ValueError):
            continue
        if name in found:
            raise ValueError(f"{words} holds two keys with the key id {name!r}")
        found[name] = key
    if not found:
        raise ValueError(f"{words} holds no public key with a key id that could have signed a token")
    return found


class Verifier:
    """The token check of one server, for the issuer, the address and the key set of its settings.

    :meth:`check` checks one token, and :meth:`verify_token` is the same check in the form in which the SDK
    asks for it. A key set in a file is read here, once, so a set that cannot stand raises a ValueError when
    the check is made. A key set at an address is fetched when the first token comes, kept for some minutes,
    and fetched again for a key id that it does not hold, as the JWT library of the SDK does it.
    """

    def __init__(self, settings: Settings) -> None:
        if settings.issuer is None or settings.resource is None or settings.keys is None:
            raise ValueError("a server without an issuer, an address and a key set checks no token")
        self.issuer = settings.issuer
        self.resource = settings.resource
        self.keys = settings.keys
        self._held: dict[str, jwt.PyJWK] | None = None
        self._fetched: jwt.PyJWKClient | None = None
        if isinstance(settings.keys, Path):
            self._held = _key_set(settings.keys)
        else:
            self._fetched = jwt.PyJWKClient(settings.keys)

    def _key(self, name: str) -> jwt.PyJWK | None:
        """The key that a token names by its key id; None for a key that a set in a file does not hold."""
        if self._held is not None:
            return self._held.get(name)
        return self._fetched.get_signing_key(name)

    def _checked(self, token: str) -> AccessToken | None:
        """What :meth:`check` gives, where nothing goes wrong on the way."""
        header = jwt.get_unverified_header(token)
        algorithm, name = header.get("alg"), header.get("kid")
        if algorithm not in ALGORITHMS or not isinstance(name, str) or not name:
            return None
        key = self._key(name)
        if key is None or key.key_type != ALGORITHMS[algorithm]:
            return None
        claims = jwt.decode(
            token,
            key.key,
            algorithms=[algorithm],
            audience=self.resource,
            issuer=self.issuer,
            options={"require": list(_REQUIRED)},
        )
        scope = claims.get("scope", "")
        named = [claims.get(claim) for claim in _CLIENT]
        clients = [value for value in named if isinstance(value, str) and value]
        if not isinstance(scope, str) or not clients:
            return None
        subject = claims.get("sub")
        return AccessToken(
            token=token,
            client_id=clients[0],
            scopes=list(dict.fromkeys(scope.split())),
            expires_at=int(claims["exp"]),
            resource=self.resource,
            subject=subject if isinstance(subject, str) and subject else None,
        )

    def check(self, token: str) -> AccessToken | None:
        """Check one token, and give what it allows; None for a token that the server does not take.

        Taken is a token that names a key of the key set and an asymmetric algorithm which that key takes,
        is signed with that key, names the issuer and this server, and has not ended. Its client is the
        first of the claims client_id, azp and sub that it carries, and its scopes are the names in its claim
        scope, a text with blanks between them. Nothing else of the token is kept.

        Whatever goes wrong while a token is checked, also a key set that cannot be fetched, the token is
        not taken: the check fails closed, and it raises nothing. A key set that cannot be fetched is told
        in the log, in the words of :data:`NOT_FETCHED` with its address and with nothing of the token.
        """
        try:
            return self._checked(token)
        except jwt.PyJWKClientConnectionError:
            logger.warning(NOT_FETCHED, self.keys)
            return None
        except Exception:
            return None

    async def verify_token(self, token: str) -> AccessToken | None:
        """Check one token as the SDK asks for it, in a worker thread, since the check may fetch keys."""
        return await to_thread.run_sync(self.check, token)
