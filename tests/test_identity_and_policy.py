import pytest

from aiplat.common import identity as ident
from aiplat.common.store import shape
from aiplat.mcp_gateway.app import AGENTS, allowed

SECRET = "s3cret"


def signed(agent="support-assistant", user="amit", tenant="acme"):
    return {
        ident.H_VERIFIED_AGENT: agent, ident.H_USER: user, ident.H_TENANT: tenant,
        ident.H_SIGNATURE: ident.sign(SECRET, agent, user, tenant),
    }


def test_signed_identity_is_accepted():
    caller = ident.caller_from_signed_headers(signed(), SECRET)
    assert (caller.agent_id, caller.user_id, caller.tenant_id, caller.attended) == ("support-assistant", "amit", "acme", True)


def test_changing_the_tenant_breaks_the_signature():
    headers = signed()
    headers[ident.H_TENANT] = "zenith"
    with pytest.raises(PermissionError):
        ident.caller_from_signed_headers(headers, SECRET)


def test_unsigned_request_is_refused():
    with pytest.raises(PermissionError):
        ident.caller_from_signed_headers({ident.H_VERIFIED_AGENT: "x", ident.H_TENANT: "acme"}, SECRET)


def test_allow_list_is_deny_by_default():
    assert allowed("support-assistant", "crm_update_customer_plan")
    assert allowed("nightly-digest", "tickets_search_tickets")
    assert not allowed("nightly-digest", "tickets_close_ticket")
    assert not allowed("unknown-agent", "crm_list_customers")


def test_unattended_agent_is_read_only_and_needs_no_user():
    digest = AGENTS["nightly-digest"]
    assert digest["read_only"] is True and digest["requires_user"] is False
    assert AGENTS["support-assistant"]["requires_user"] is True


def test_audit_shape_hides_values():
    assert shape({"name": "Initech", "seats": 40, "tags": ["a", "b"]}) == {"name": "str[7]", "seats": "int", "tags": "list[2]"}
