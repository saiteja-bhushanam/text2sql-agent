"""CloudFormation template + deploy script: structural checks that need no AWS account."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "deploy" / "agentcore.yaml"


@pytest.fixture(scope="module")
def template():
    from cfnlint.decode import cfn_yaml
    return cfn_yaml.load(str(TEMPLATE))


@pytest.fixture(scope="module")
def deploy_module():
    spec = importlib.util.spec_from_file_location("deploy_script", ROOT / "deploy" / "deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_template_passes_cfn_lint():
    proc = subprocess.run([sys.executable, "-c", "from cfnlint.runner import main; main()", str(TEMPLATE),
                           "--regions", "us-east-1", "eu-west-1"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_guardrail_filters_prompt_attacks_on_input_only(template):
    filters = {f["Type"]: f for f in template["Resources"]["Guardrail"]["Properties"]["ContentPolicyConfig"]["FiltersConfig"]}
    assert set(filters) == {"HATE", "INSULTS", "SEXUAL", "VIOLENCE", "MISCONDUCT", "PROMPT_ATTACK"}
    assert filters["PROMPT_ATTACK"]["InputStrength"] == "HIGH" and filters["PROMPT_ATTACK"]["OutputStrength"] == "NONE"
    assert all(f["InputStrength"] == f["OutputStrength"] == "HIGH" for t, f in filters.items() if t != "PROMPT_ATTACK")


def test_guardrail_masks_pii_and_phi_identifiers(template):
    cfg = template["Resources"]["Guardrail"]["Properties"]["SensitiveInformationPolicyConfig"]
    types = {e["Type"] for e in cfg["PiiEntitiesConfig"]}
    assert {"NAME", "EMAIL", "PHONE", "ADDRESS", "US_SOCIAL_SECURITY_NUMBER", "CREDIT_DEBIT_CARD_NUMBER",
            "CA_HEALTH_NUMBER", "UK_NATIONAL_HEALTH_SERVICE_NUMBER"} <= types
    assert all(e["Action"] == {"Ref": "PiiAction"} for e in cfg["PiiEntitiesConfig"] + cfg["RegexesConfig"])
    assert {r["Name"] for r in cfg["RegexesConfig"]} >= {"medical-record-number", "national-provider-identifier",
                                                         "dea-number", "health-plan-member-id",
                                                         "medicare-beneficiary-identifier"}


def test_regexes_match_what_they_claim_to_and_not_salesforce_ids(template):
    import re
    patterns = {r["Name"]: re.compile(r["Pattern"]) for r in
                template["Resources"]["Guardrail"]["Properties"]["SensitiveInformationPolicyConfig"]["RegexesConfig"]}
    assert patterns["medical-record-number"].search("patient MRN: 00123456")
    assert patterns["national-provider-identifier"].search("NPI 1234567890")
    assert patterns["dea-number"].search("DEA AB1234567")
    assert patterns["health-plan-member-id"].search("Member ID: XYZ123456789")
    assert patterns["medicare-beneficiary-identifier"].search("1EG4-TE5-MK73".replace("-", ""))
    for name, pat in patterns.items():
        assert not pat.search("001Hn00001AbCdEfGh"), f"{name} must not match a Salesforce record id"


def test_runtime_is_direct_code_deploy_with_bedrock_providers_and_a_pinned_guardrail(template):
    props = template["Resources"]["Runtime"]["Properties"]
    code = props["AgentRuntimeArtifact"]["CodeConfiguration"]
    assert code["Runtime"] == "PYTHON_3_13" and code["EntryPoint"] == ["main.py"]
    assert "ContainerConfiguration" not in props["AgentRuntimeArtifact"]
    env = props["EnvironmentVariables"]
    assert env["TEXT2SQL_LLM_PROVIDER"] == env["TEXT2SQL_EMBEDDINGS_PROVIDER"] == "bedrock"
    assert env["BEDROCK_GUARDRAIL_VERSION"] == {"Fn::GetAtt": ["GuardrailVersion", "Version"]}   # numbered, never DRAFT
    assert props["ProtocolConfiguration"] == "HTTP"
    assert "AuthorizerConfiguration" not in props          # default = IAM (SigV4) authorisation


def test_no_credentials_in_the_template_or_runtime_environment(template):
    env = template["Resources"]["Runtime"]["Properties"]["EnvironmentVariables"]
    assert not {"SF_CLIENT_SECRET", "SF_CLIENT_ID", "SF_REFRESH_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"} & set(env)
    assert env["SALESFORCE_SECRET_ARN"] == {"Ref": "SalesforceSecretArn"}      # only a pointer to the secret
    assert "SecretString" not in TEMPLATE.read_text()


def test_role_trust_is_scoped_against_confused_deputy(template):
    statement = template["Resources"]["RuntimeRole"]["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]
    assert statement["Principal"] == {"Service": "bedrock-agentcore.amazonaws.com"}
    assert {"aws:SourceAccount"} <= set(statement["Condition"]["StringEquals"]) and "aws:SourceArn" in statement["Condition"]["ArnLike"]


def test_claude_invocation_is_only_allowed_with_the_guardrail_attached(template):
    statements = template["Resources"]["RuntimeRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
    enforced = next(s for s in statements if isinstance(s, dict) and "Fn::If" in s)["Fn::If"]
    assert enforced[0] == "EnforceGuardrail"
    assert enforced[1]["Sid"] == "ClaudeOnlyWithGuardrail" and "bedrock:GuardrailIdentifier" in enforced[1]["Condition"]["StringEquals"]
    assert any(s.get("Action") == "bedrock:ApplyGuardrail" for s in statements if isinstance(s, dict) and "Action" in s)


def test_deploy_script_sends_only_parameters_the_template_declares(deploy_module, template, tmp_path, monkeypatch):
    session = MagicMock()
    session.client.return_value.describe_stacks.side_effect = [Exception("missing"), {"Stacks": [{"Outputs": []}]}]
    monkeypatch.setattr("boto3.Session", lambda region_name=None: session)
    from botocore.exceptions import ClientError
    session.client.return_value.describe_stacks.side_effect = [ClientError({"Error": {"Code": "ValidationError", "Message": "does not exist"}}, "DescribeStacks"),
                                                               {"Stacks": [{"Outputs": []}]}]
    zip_path = tmp_path / "pkg.zip"
    zip_path.write_bytes(b"zip")
    args = deploy_module.argparse.Namespace(
        region="us-east-1", agent_name="text2sql_agent", bucket="code-bucket", stack_name="text2sql-agent",
        secret_arn="arn:aws:secretsmanager:us-east-1:123456789012:secret:sf-abc", pii_action="ANONYMIZE",
        kms_key_arn=None, network_mode="PUBLIC", subnets=[], security_groups=[], guardrail_version_description="initial")
    deploy_module.deploy_stack(args, zip_path)

    create = session.client.return_value.create_stack.call_args.kwargs
    sent = {p["ParameterKey"] for p in create["Parameters"]}
    declared = set(template["Parameters"])
    assert sent <= declared, f"parameters not in the template: {sent - declared}"
    required = {k for k, v in template["Parameters"].items() if "Default" not in v}
    assert required <= sent, f"required parameters not provided: {required - sent}"
    assert create["Capabilities"] == ["CAPABILITY_IAM"]
    key = next(p["ParameterValue"] for p in create["Parameters"] if p["ParameterKey"] == "CodeKey")
    assert key.startswith("text2sql_agent/") and key.endswith(".zip")           # content-addressed


def test_deploy_script_validates_arguments_before_building(deploy_module, monkeypatch):
    monkeypatch.setattr(deploy_module, "build_zip", lambda *a, **k: pytest.fail("must not build before validating"))
    monkeypatch.setattr(sys, "argv", ["deploy.py"])
    with pytest.raises(SystemExit, match="--bucket and --secret-arn"):
        deploy_module.main()
    monkeypatch.setattr(sys, "argv", ["deploy.py", "--bucket", "b", "--secret-arn", "a", "--network-mode", "VPC"])
    with pytest.raises(SystemExit, match="--subnets"):
        deploy_module.main()
