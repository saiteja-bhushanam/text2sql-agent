#!/usr/bin/env python3
"""Build the AgentCore direct-code-deployment zip, upload it to S3, and deploy deploy/agentcore.yaml.

    python deploy/deploy.py --bucket my-code-bucket --secret-arn arn:aws:secretsmanager:... --region us-east-1
    python deploy/deploy.py --build-only        # just build + size-check the zip, touch nothing in AWS

Prerequisites: `uv`, AWS credentials, an existing S3 bucket, a Secrets Manager secret holding the Salesforce
credentials (see README), and a catalog.json next to the project (or --catalog).
The zip is built for linux/arm64 (the AgentCore default) with Python 3.13 manylinux_2_28 wheels and is content-addressed,
so unchanged code does not trigger a runtime update.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
PYTHON_VERSION = "3.13"
# AgentCore Runtime defaults to arm64. Current NumPy wheels need manylinux_2_28 (glibc 2.28); the Python 3.13
# runtime is Amazon Linux 2023 (glibc 2.34), which satisfies that. Override with --platform if you need to.
PLATFORM = "aarch64-manylinux_2_28"
MAX_ZIP_BYTES = 250 * 1024 * 1024           # AgentCore limit: 250 MB zipped (750 MB unzipped)
_FIXED_TIME = (2020, 1, 1, 0, 0, 0)         # deterministic archives -> stable hashes


def build_zip(catalog: Path, platform: str = PLATFORM) -> Path:
    if not catalog.exists():
        sys.exit(f"catalog not found: {catalog}  (run `text2sql build-catalog` or pass --catalog)")
    shutil.rmtree(BUILD, ignore_errors=True)
    pkg = BUILD / "package"
    pkg.mkdir(parents=True)

    reqs = BUILD / "requirements.txt"
    common = ["--python-version", PYTHON_VERSION, "--python-platform", platform]
    run(["uv", "pip", "compile", str(ROOT / "pyproject.toml"), "--extra", "agentcore", *common, "-q", "-o", str(reqs)])
    run(["uv", "pip", "install", *common, "--target", str(pkg), "--only-binary=:all:", "-q", "-r", str(reqs)])

    shutil.copytree(ROOT / "text2sql", pkg / "text2sql", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "main.py", pkg / "main.py")
    shutil.copy2(catalog, pkg / "catalog.json")

    out = BUILD / "deployment_package.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(p for p in pkg.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            info = zipfile.ZipInfo(str(path.relative_to(pkg)), _FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if path.stat().st_mode & 0o111 else 0o644) << 16   # AgentCore needs 644/755
            z.writestr(info, path.read_bytes())
    size = out.stat().st_size
    if size > MAX_ZIP_BYTES:
        sys.exit(f"zip is {size / 1e6:.0f} MB, above the 250 MB AgentCore limit")
    print(f"built {out.relative_to(ROOT)}  ({size / 1e6:.1f} MB, {sum(1 for _ in pkg.rglob('*') if _.is_file())} files)")
    return out


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deploy_stack(args, zip_path: Path) -> None:
    import boto3
    from botocore.exceptions import ClientError

    session = boto3.Session(region_name=args.region)
    account = session.client("sts").get_caller_identity()["Account"]
    key = f"{args.agent_name}/{sha256(zip_path)[:16]}.zip"

    print(f"uploading s3://{args.bucket}/{key}")
    session.client("s3").upload_file(str(zip_path), args.bucket, key, ExtraArgs={"ExpectedBucketOwner": account})

    params = {
        "AgentName": args.agent_name, "CodeBucket": args.bucket, "CodeKey": key,
        "SalesforceSecretArn": args.secret_arn, "PiiAction": args.pii_action,
        "GuardrailKmsKeyArn": args.kms_key_arn or "", "NetworkMode": args.network_mode,
        "VpcSubnetIds": ",".join(args.subnets), "VpcSecurityGroupIds": ",".join(args.security_groups),
        "GuardrailVersionDescription": args.guardrail_version_description,
    }
    cfn = session.client("cloudformation")
    kwargs = dict(
        StackName=args.stack_name,
        TemplateBody=(ROOT / "deploy" / "agentcore.yaml").read_text(),
        Parameters=[{"ParameterKey": k, "ParameterValue": v} for k, v in params.items()],
        Capabilities=["CAPABILITY_IAM"],
    )
    try:
        cfn.describe_stacks(StackName=args.stack_name)
        exists = True
    except ClientError:
        exists = False
    try:
        if exists:
            cfn.update_stack(**kwargs)
            waiter = "stack_update_complete"
        else:
            cfn.create_stack(**kwargs)
            waiter = "stack_create_complete"
    except ClientError as exc:
        if "No updates are to be performed" in str(exc):
            print("stack is already up to date")
            waiter = None
        else:
            raise
    if waiter:
        print(f"waiting for {waiter} ...")
        cfn.get_waiter(waiter).wait(StackName=args.stack_name, WaiterConfig={"Delay": 15, "MaxAttempts": 80})
    for out in cfn.describe_stacks(StackName=args.stack_name)["Stacks"][0].get("Outputs", []):
        print(f"{out['OutputKey']}: {out['OutputValue']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-only", action="store_true", help="build and size-check the zip, then stop")
    p.add_argument("--catalog", type=Path, default=ROOT / "catalog.json")
    p.add_argument("--platform", default=PLATFORM, help="uv --python-platform for the wheels (default: %(default)s)")
    p.add_argument("--region", default=None)
    p.add_argument("--stack-name", default="text2sql-agent")
    p.add_argument("--agent-name", default="text2sql_agent")
    p.add_argument("--bucket", help="existing S3 bucket for the code zip")
    p.add_argument("--secret-arn", help="Secrets Manager secret with the Salesforce credentials")
    p.add_argument("--pii-action", choices=["ANONYMIZE", "BLOCK"], default="ANONYMIZE")
    p.add_argument("--kms-key-arn", help="customer-managed KMS key for the guardrail (recommended for HIPAA/GDPR)")
    p.add_argument("--network-mode", choices=["PUBLIC", "VPC"], default="PUBLIC")
    p.add_argument("--subnets", nargs="*", default=[])
    p.add_argument("--security-groups", nargs="*", default=[])
    p.add_argument("--guardrail-version-description", default="initial",
                   help="change it to publish a new numbered guardrail version after editing the guardrail")
    args = p.parse_args()

    if not args.build_only:      # fail fast, before the (slow) build
        if not (args.bucket and args.secret_arn):
            sys.exit("--bucket and --secret-arn are required to deploy")
        if args.network_mode == "VPC" and not (args.subnets and args.security_groups):
            sys.exit("--network-mode VPC needs --subnets and --security-groups")
    zip_path = build_zip(args.catalog, args.platform)
    if not args.build_only:
        deploy_stack(args, zip_path)


if __name__ == "__main__":
    main()
