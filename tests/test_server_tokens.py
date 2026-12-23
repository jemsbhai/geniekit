"""The token check of a server: its three settings, the key set of the issuer, and one token at a time.

No server runs here and no request is made: the check is called as the part of a server that serves over HTTP
calls it. The keys are made in the test, a key set at an address is a stand-in inside the test, and every
token is signed here. No release of real patients is read.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import io
import json
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from geniekit import cli

pytest.importorskip("mcp", reason="the server needs the SDK that the extra mcp brings")

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
from mcp.server.auth.provider import AccessToken

from geniekit.server import Settings, app, tokens

ISSUER = "https://issuer.example"
RESOURCE = "http://127.0.0.1:8000/mcp"
ADDRESS = "https://issuer.example/keys.json"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def made() -> dict:
    """The private keys of the issuer, made once for the file: one of each type that can sign a token."""
    return {
        "r1": rsa.generate_private_key(public_exponent=65537, key_size=2048),
        "e1": ec.generate_private_key(ec.SECP256R1()),
        "d1": ed25519.Ed25519PrivateKey.generate(),
    }


def public(made: dict, **more: dict) -> dict:
    """The key set of the issuer: the public half of each key under its key id, as a JSON Web Key Set."""
    by_type = {
        "r1": jwt.algorithms.RSAAlgorithm,
        "e1": jwt.algorithms.ECAlgorithm,
        "d1": jwt.algorithms.OKPAlgorithm,
    }
    keys = [
        {**by_type[name].to_jwk(key.public_key(), as_dict=True), "kid": name} for name, key in made.items()
    ]
    return {"keys": [*keys, *more.values()]}


def checking(folder: Path, held: dict) -> tokens.Verifier:
    """The token check of a server whose key set is this one, in a file of the test."""
    file = folder / "keys.json"
    file.write_text(json.dumps(held), encoding="utf-8")
    return tokens.Verifier(Settings(issuer=ISSUER, resource=RESOURCE, keys=file))


def signed(
    made: dict, name: str = "e1", algorithm: str = "ES256", header: dict | None = None, **claims: object
) -> str:
    """A token of the issuer for this server that ends in a minute, signed with one of its keys."""
    told = {"iss": ISSUER, "aud": RESOURCE, "exp": int(time.time()) + 60, "sub": "someone", **claims}
    told = {claim: value for claim, value in told.items() if value is not None}
    return jwt.encode(told, made[name], algorithm=algorithm, headers={"kid": name, **(header or {})})


def unsigned(header: dict, claims: dict, signature: bytes = b"") -> str:
    """A token that is put together by hand, with whatever stands for its signature."""
    parts = [json.dumps(header).encode("utf-8"), json.dumps(claims).encode("utf-8"), signature]
    return ".".join(base64.urlsafe_b64encode(part).rstrip(b"=").decode("ascii") for part in parts)


# ----------------------------------------------------------------------------- the settings
def test_the_settings_hold_the_issuer_the_address_and_the_key_set(tmp_path):
    file = tmp_path / "keys.json"
    file.write_text("{}", encoding="utf-8")
    assert (Settings().issuer, Settings().resource, Settings().keys) == (None, None, None)
    given = Settings(issuer=ISSUER, resource=RESOURCE, keys=file)
    assert (given.issuer, given.resource, given.keys) == (ISSUER, RESOURCE, file)
    assert given == Settings(issuer=ISSUER, resource=RESOURCE, keys=str(file)) and given != Settings()
    # the key set is a file, held as a path, or an https address, held as the text that was given
    assert isinstance(given.keys, Path)
    assert Settings(issuer=ISSUER, resource=RESOURCE, keys=ADDRESS).keys == ADDRESS
    # the three are given together
    for some in (
        {"issuer": ISSUER},
        {"resource": RESOURCE, "keys": file},
        {"issuer": ISSUER, "keys": ADDRESS},
    ):
        with pytest.raises(ValueError, match=r"the token check needs .* together, and .* is not given"):
            Settings(**some)
    # an address is an http or https address without a fragment, taken letter for letter
    for wrong in (
        "issuer.example",
        "ftp://issuer.example",
        "https://",
        "https://issuer.example/#x",
        " " + ISSUER,
    ):
        with pytest.raises(
            ValueError, match=r"the address of the issuer of the tokens, .* is no http or https"
        ):
            Settings(issuer=wrong, resource=RESOURCE, keys=file)
        with pytest.raises(ValueError, match=r"the address of the server, .* is no http or https address"):
            Settings(issuer=ISSUER, resource=wrong, keys=file)
    for name in ("issuer", "resource"):
        with pytest.raises(TypeError, match=f"{name} must be an address as a text"):
            Settings(**{"issuer": ISSUER, "resource": RESOURCE, "keys": file, name: 7})
    # a key set is a file that exists, and it is fetched over https alone
    for wrong in (tmp_path / "missing.json", tmp_path):
        with pytest.raises(ValueError, match=r"the key set of the issuer, .* does not exist or is no file"):
            Settings(issuer=ISSUER, resource=RESOURCE, keys=wrong)
    for wrong in ("http://issuer.example/keys.json", "HTTP://issuer.example/keys.json", "https://"):
        with pytest.raises(
            ValueError, match="is no https address, and a key set is fetched over https alone"
        ):
            Settings(issuer=ISSUER, resource=RESOURCE, keys=wrong)
    with pytest.raises(TypeError, match="keys must be the path of a file or an https address"):
        Settings(issuer=ISSUER, resource=RESOURCE, keys=7)
    with pytest.raises(dataclasses.FrozenInstanceError):
        given.issuer = "https://other.example"


def test_the_subcommand_takes_the_three_settings_of_the_token_check(tmp_path, monkeypatch, capsys):
    file = tmp_path / "keys.json"
    file.write_text("{}", encoding="utf-8")
    seen = []
    monkeypatch.setattr(app, "run", lambda settings: seen.append(settings) or 0)
    words = ["--issuer", ISSUER, "--resource", RESOURCE]
    assert cli.main(["mcp", *words, "--keys", str(file)]) == 0
    assert cli.main(["mcp", *words, "--keys", ADDRESS]) == 0
    assert seen == [
        Settings(issuer=ISSUER, resource=RESOURCE, keys=file),
        Settings(issuer=ISSUER, resource=RESOURCE, keys=ADDRESS),
    ]
    assert capsys.readouterr() == ("", "")
    # left out, there is none of the three: the arguments have no default
    args = cli.build_parser().parse_args(["mcp"])
    assert (args.issuer, args.resource, args.keys) == (None, None, None)
    # what cannot stand ends the command before a server runs, and standard output stays empty
    for wrong, named in (
        (words, "the key set of the issuer is not given"),
        ([*words, "--keys", str(tmp_path / "missing.json")], "does not exist or is no file"),
        (
            ["--issuer", "issuer.example", "--resource", RESOURCE, "--keys", str(file)],
            "is no http or https address",
        ),
    ):
        assert cli.main(["mcp", *wrong]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.startswith("error: ") and named in captured.err
    assert len(seen) == 2
    # the arguments are told with the command
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", "--help"])
    told = capsys.readouterr().out
    assert stopped.value.code == 0 and all(name in told for name in ("--issuer", "--resource", "--keys"))


# ----------------------------------------------------------------------------- the key set
def test_a_key_set_in_a_file_holds_public_keys_that_a_token_can_name(tmp_path, made):
    check = checking(tmp_path, public(made))
    assert (check.issuer, check.resource) == (ISSUER, RESOURCE)
    assert check.check(signed(made)) is not None
    # a key for encryption and a key that cannot be read are passed over, as is one without a key id
    e1 = public(made)["keys"][1]
    more = {
        "for encryption": {**e1, "kid": "x1", "use": "enc"},
        "of no curve": {**e1, "kid": "x2", "crv": "P-000"},
        "without a key id": {name: value for name, value in e1.items() if name != "kid"},
        "of another kind": {"kty": "XX", "kid": "x3"},
    }
    check = checking(tmp_path, public(made, **more))
    assert check.check(signed(made)) is not None
    for name in ("x1", "x2", "x3"):
        assert check.check(signed(made, header={"kid": name})) is None
    # what is no key set for the server is refused when the check is made
    private = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(made["e1"]))
    for held, named in (
        ([], "is no JSON Web Key Set: it has no list of keys"),
        ({"keys": "e1"}, "is no JSON Web Key Set: it has no list of keys"),
        ({"keys": []}, "holds no public key with a key id that could have signed a token"),
        (
            {"keys": [more["for encryption"], 7]},
            "holds no public key with a key id that could have signed a token",
        ),
        (
            {"keys": [more["without a key id"]]},
            "holds no public key with a key id that could have signed a token",
        ),
        (public(made, own={**private, "kid": "p1"}), "holds a private key or a shared secret"),
        (
            public(made, shared={"kty": "oct", "k": "c2VjcmV0", "kid": "s1"}),
            "holds a private key or a shared secret",
        ),
        (public(made, twice={**e1, "kid": "r1"}), "holds two keys with the key id 'r1'"),
    ):
        with pytest.raises(ValueError, match=rf"the key set of the issuer, .* {named}"):
            checking(tmp_path, held)
    (tmp_path / "keys.json").write_text("not JSON", encoding="utf-8")
    with pytest.raises(ValueError, match=r"the key set of the issuer, .* cannot be read as JSON"):
        tokens.Verifier(Settings(issuer=ISSUER, resource=RESOURCE, keys=tmp_path / "keys.json"))
    with pytest.raises(ValueError, match="checks no token"):
        tokens.Verifier(Settings())


# ----------------------------------------------------------------------------- one token
def test_a_token_of_the_issuer_for_this_server_is_taken_with_what_it_allows(tmp_path, made, caplog):
    check = checking(tmp_path, public(made))
    ends = int(time.time()) + 60
    token = signed(made, exp=ends, scope="geniekit:read geniekit:tables", client_id="a client")
    taken = check.check(token)
    assert isinstance(taken, AccessToken)
    assert taken.model_dump() == {
        "token": token,
        "client_id": "a client",
        "scopes": ["geniekit:read", "geniekit:tables"],
        "expires_at": ends,
        "resource": RESOURCE,
        "subject": "someone",
        "claims": None,
    }
    # every asymmetric algorithm that its key takes, also the second kind of signature of an RSA key
    for name, algorithms in (
        ("r1", ("RS256", "RS384", "RS512", "PS256", "PS384", "PS512")),
        ("e1", ("ES256",)),
    ):
        for algorithm in algorithms:
            assert check.check(signed(made, name, algorithm)).client_id == "someone", algorithm
    assert check.check(signed(made, "d1", "EdDSA")).subject == "someone"
    assert sorted(tokens.ALGORITHMS) == [
        "ES256",
        "ES384",
        "ES512",
        "EdDSA",
        "PS256",
        "PS384",
        "PS512",
        "RS256",
        "RS384",
        "RS512",
    ]
    # the server may be one of several that the token is issued for
    assert check.check(signed(made, aud=["https://other.example", RESOURCE])).resource == RESOURCE
    # the client is the first of client_id, azp and sub, and a token without a subject has none
    assert check.check(signed(made, azp="a party")).client_id == "a party"
    assert check.check(signed(made, azp="a party", client_id="a client")).client_id == "a client"
    assert check.check(signed(made, sub=None, azp="a party")).subject is None
    # the scopes are the names of the claim scope, each once, in its order; a token without the claim has none
    assert check.check(signed(made, scope=" geniekit:write  geniekit:read geniekit:write ")).scopes == [
        "geniekit:write",
        "geniekit:read",
    ]
    assert check.check(signed(made)).scopes == [] and check.check(signed(made, scope="")).scopes == []
    assert tokens.SCOPES == ("geniekit:read", "geniekit:tables", "geniekit:write")
    assert (tokens.READ, tokens.TABLES, tokens.WRITE) == tokens.SCOPES
    # nothing of a token is logged
    assert caplog.records == []


def test_a_token_that_cannot_be_checked_is_refused_without_a_reason(tmp_path, made, caplog, monkeypatch):
    check = checking(tmp_path, public(made))
    now = int(time.time())
    claims = {"iss": ISSUER, "aud": RESOURCE, "exp": now + 60, "sub": "someone"}
    pem = (
        made["r1"]
        .public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    )
    head = {"alg": "HS256", "typ": "JWT", "kid": "r1"}
    body = unsigned(head, claims).rsplit(".", 1)[0]
    forged = unsigned(head, claims, hmac.new(pem, body.encode("ascii"), hashlib.sha256).digest())
    other = {"e1": ec.generate_private_key(ec.SECP256R1())}
    refused = {
        "no token": "",
        "no token of three parts": "not a token",
        "signed with the public key as a shared secret": forged,
        "not signed": unsigned({"alg": "none", "kid": "e1"}, claims),
        "an algorithm that is not known": unsigned({"alg": "XS256", "kid": "e1"}, claims, b"x"),
        "no key id": jwt.encode(claims, made["e1"], algorithm="ES256"),
        "a key id that is no text": unsigned({"alg": "ES256", "kid": 7}, claims, b"x"),
        "a key that the set does not hold": signed(made, header={"kid": "e2"}),
        "a key of another type than the algorithm takes": signed(made, "e1", header={"kid": "r1"}),
        "an RSA signature under the name of the other key": signed(made, "r1", "RS256", header={"kid": "e1"}),
        "signed by another key under the same key id": signed(other),
        "ended": signed(made, exp=now - 1),
        "without an end": signed(made, exp=None),
        "of another issuer": signed(made, iss="https://other.example"),
        "of the issuer with a slash more": signed(made, iss=ISSUER + "/"),
        "without an issuer": signed(made, iss=None),
        "for another server": signed(made, aud="http://127.0.0.1:8000/other"),
        "for several other servers": signed(made, aud=["https://other.example", RESOURCE + "/"]),
        "for no server": signed(made, aud=None),
        "not valid yet": signed(made, nbf=now + 600),
        "scopes that are no text": signed(made, scope=["geniekit:read"]),
        "of no one": signed(made, sub=None),
        "of no one with a name": signed(made, sub="", client_id=7),
    }
    for why, token in refused.items():
        assert check.check(token) is None, why
    # these the server refuses by a rule of its own, before the library could object to them
    for why in (
        "signed with the public key as a shared secret",
        "not signed",
        "an algorithm that is not known",
        "no key id",
        "a key that the set does not hold",
        "a key of another type than the algorithm takes",
        "an RSA signature under the name of the other key",
        "scopes that are no text",
        "of no one",
        "of no one with a name",
    ):
        assert check._checked(refused[why]) is None, why
    # a token has to say when it ends: the library is told to ask for that
    with pytest.raises(jwt.MissingRequiredClaimError):
        check._checked(refused["without an end"])
    # a token that was changed after it was signed
    token = signed(made, scope="geniekit:read")
    assert check.check(token).scopes == ["geniekit:read"]
    head, body, signature = token.split(".")
    more = unsigned({}, {**claims, "scope": "geniekit:read geniekit:write"}).split(".")[1]
    assert check.check(f"{head}.{more}.{signature}") is None
    # nothing of a refused token is logged, and no reason is given
    assert caplog.records == []

    # whatever goes wrong on the way, the token is not taken, and no error leaves the check
    def broken(*given, **options):
        raise RuntimeError("anything")

    assert check.check(token) is not None
    monkeypatch.setattr(jwt, "decode", broken)
    assert check.check(token) is None
    with pytest.raises(RuntimeError):
        check._checked(token)


@pytest.mark.anyio
async def test_the_check_is_what_the_sdk_asks_for_each_request(tmp_path, made):
    check = checking(tmp_path, public(made))
    token = signed(made, scope="geniekit:read")
    assert await check.verify_token(token) == check.check(token)
    assert (await check.verify_token(token)).scopes == ["geniekit:read"]
    assert await check.verify_token(signed(made, exp=1)) is None
    assert await check.verify_token("not a token") is None


def test_a_key_set_at_an_address_is_fetched_when_a_token_comes_and_kept(tmp_path, made, monkeypatch):
    fetched, held = [], [public(made)]

    def opening(*handlers):
        def fetch(request, timeout=None):
            fetched.append(request.full_url)
            if held[-1] is None:
                raise urllib.error.URLError("no route to the issuer")
            return io.BytesIO(json.dumps(held[-1]).encode("utf-8"))

        return SimpleNamespace(open=fetch)

    monkeypatch.setattr(urllib.request, "build_opener", opening)
    check = tokens.Verifier(Settings(issuer=ISSUER, resource=RESOURCE, keys=ADDRESS))
    # nothing is fetched before a token comes
    assert fetched == []
    assert check.check(signed(made, scope="geniekit:read")).scopes == ["geniekit:read"]
    assert check.check(signed(made, "r1", "PS256")) is not None
    assert check.check(signed(made, exp=1)) is None
    # the set was fetched once, from the address of the settings
    assert fetched == [ADDRESS]
    # a token that is refused for what it says causes no fetch, and neither does a key id just looked for
    for token in (
        "not a token",
        signed(made, aud="https://other.example"),
        signed(made, header={"kid": "e2"}),
    ):
        assert check.check(token) is None
    assert fetched == [ADDRESS]
    # a token without a key id is refused by the server itself, and the set is not asked for it
    claims = {"iss": ISSUER, "aud": RESOURCE, "exp": int(time.time()) + 60, "sub": "someone"}
    nameless = jwt.encode(claims, made["e1"], algorithm="ES256")
    assert check._checked(nameless) is None and fetched == [ADDRESS]
    # an issuer that cannot be reached: no token is taken, and no error leaves the check
    held.append(None)
    late = tokens.Verifier(Settings(issuer=ISSUER, resource=RESOURCE, keys=ADDRESS))
    assert late.check(signed(made)) is None
    assert fetched == [ADDRESS, ADDRESS]
    # a set that is no key set
    held.append({"keys": []})
    assert (
        tokens.Verifier(Settings(issuer=ISSUER, resource=RESOURCE, keys=ADDRESS)).check(signed(made)) is None
    )


def test_a_key_set_that_cannot_be_fetched_is_told_in_the_log_without_the_token(made, monkeypatch, caplog):
    held = [None]

    def opening(*handlers):
        def fetch(request, timeout=None):
            if held[-1] is None:
                raise urllib.error.URLError("no route to the issuer")
            return io.BytesIO(json.dumps(held[-1]).encode("utf-8"))

        return SimpleNamespace(open=fetch)

    monkeypatch.setattr(urllib.request, "build_opener", opening)
    check = tokens.Verifier(Settings(issuer=ISSUER, resource=RESOURCE, keys=ADDRESS))
    token = signed(made, scope="geniekit:read")
    # nothing is fetched when the check is made, so nothing is told then
    assert caplog.records == []
    assert check.check(token) is None
    # the operator is told once for the fetch that failed: the address of the key set, in fixed words
    (record,) = caplog.records
    assert (record.name, record.levelname) == ("geniekit.server.tokens", "WARNING")
    assert record.getMessage() == tokens.NOT_FETCHED % ADDRESS and ADDRESS in record.getMessage()
    assert record.getMessage().startswith("The key set of the issuer could not be fetched from https://")
    # nothing of the token is in the line, and nothing of what the fetch said
    assert token not in caplog.text and "no route" not in caplog.text
    # once the set can be fetched the same token is taken, and a token that is refused for what it says or
    # for a key id that the set does not hold is refused without a line
    held.append(public(made))
    assert check.check(token).scopes == ["geniekit:read"]
    assert check.check(signed(made, exp=1)) is None
    assert check.check(signed(made, header={"kid": "e2"})) is None
    assert len(caplog.records) == 1
