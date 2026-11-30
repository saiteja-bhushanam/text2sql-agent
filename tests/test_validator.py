"""sqlglot validator: SELECT-only, SOQL rules, metadata checks."""

import pytest

from conftest import ConceptEmbeddings, FakeLLM, make_catalog
from text2sql.errors import SoqlValidationError
from text2sql.schema_agent import SchemaAgent
from text2sql.soql_validator import SoqlValidator


@pytest.fixture
def validator(sf):
    return SoqlValidator(SchemaAgent(sf, FakeLLM(), make_catalog(), ConceptEmbeddings()), row_limit=50)


@pytest.mark.parametrize("soql", [
    "SELECT Id, Name FROM Account",
    "SELECT Id, LastName, Account.Name, Account.Owner.Name FROM Contact LIMIT 5",
    "SELECT Name, (SELECT LastName, Email FROM Contacts) FROM Account WHERE Industry = 'Banking'",
    "SELECT Name, (SELECT Name FROM Opportunities WHERE IsWon = true) AS wins FROM Account",
    "SELECT Id FROM Account WHERE Id IN (SELECT AccountId FROM Opportunity WHERE IsWon = true)",
    "SELECT StageName, SUM(Amount) total, COUNT(Id) n FROM Opportunity GROUP BY StageName "
    "HAVING SUM(Amount) > 1000 ORDER BY SUM(Amount) DESC NULLS LAST LIMIT 10",
    "SELECT COUNT() FROM Account WHERE CreatedDate = THIS_YEAR",
    "SELECT Name FROM Opportunity WHERE CloseDate > LAST_N_DAYS:30 AND CloseDate < NEXT_N_MONTHS:2",
    "SELECT Id FROM Account WHERE Name = 'O\\'Brien'",
    "SELECT Id FROM Account WHERE Name = 'TODAY'",
    "SELECT FIELDS(STANDARD) FROM Account LIMIT 5",
    "select id, name from ACCOUNT a where a.name like 'A%'",
    "SELECT Id FROM Account;",
])
def test_valid_soql_passes(validator, soql):
    assert validator.validate(soql).soql


def test_limit_is_enforced_only_when_missing(validator):
    assert validator.validate("SELECT Id FROM Account").soql == "SELECT Id FROM Account LIMIT 50"
    assert validator.validate("SELECT Id FROM Account;").soql == "SELECT Id FROM Account LIMIT 50"
    assert validator.validate("SELECT Id FROM Account LIMIT 3").soql == "SELECT Id FROM Account LIMIT 3"


def test_referenced_objects_are_reported_root_first(validator):
    q = "SELECT Name, (SELECT LastName FROM Contacts) FROM Account WHERE Id IN (SELECT AccountId FROM Opportunity)"
    assert validator.validate(q).objects == ["Account", "Contact", "Opportunity"]


@pytest.mark.parametrize("soql,needle", [
    ("DELETE FROM Account WHERE Id = '001'", "read-only"),
    ("UPDATE Account SET Name = 'x'", "read-only"),
    ("INSERT INTO Account (Name) VALUES ('x')", "read-only"),
    ("DROP TABLE Account", "read-only"),
    ("SELECT Id FROM Account; DELETE FROM Account", "Exactly one"),
    ("WITH d AS (SELECT Id FROM Account) SELECT Id FROM d", "CTE"),
    ("SELECT Id FROM Account UNION SELECT Id FROM Contact", "UNION"),
    ("SELECT * FROM Account", "SELECT *"),
    ("SELECT COUNT(*) FROM Account", "COUNT()"),
    ("SELECT a.Id FROM Account a JOIN Contact c ON c.AccountId = a.Id", "no JOIN"),
    ("", "Empty"),
    ("SELECT FROM", "Syntax error"),
    ("SELECT Id FROM Account WITH SECURITY_ENFORCED", "Syntax error"),
])
def test_rejected_before_reaching_salesforce(validator, soql, needle):
    with pytest.raises(SoqlValidationError) as exc:
        validator.validate(soql)
    assert needle in str(exc.value)


def test_unknown_object_suggests_close_match(validator):
    with pytest.raises(SoqlValidationError, match=r"Unknown or non-queryable object 'Acount'.*Account"):
        validator.validate("SELECT Id FROM Acount")
    with pytest.raises(SoqlValidationError, match="non-queryable"):
        validator.validate("SELECT Id FROM Network")


def test_unknown_field_lists_valid_fields_and_suggestion(validator):
    with pytest.raises(SoqlValidationError) as exc:
        validator.validate("SELECT Id, Industri FROM Account")
    msg = str(exc.value)
    assert "Field 'Industri' does not exist on Account" in msg and "Did you mean: Industry" in msg
    assert "AnnualRevenue" in msg


def test_unknown_field_through_relationship_path(validator):
    with pytest.raises(SoqlValidationError, match="Field 'Nme' does not exist on User"):
        validator.validate("SELECT Account.Owner.Nme FROM Contact")


def test_lookup_id_is_not_a_relationship(validator):
    with pytest.raises(SoqlValidationError, match="'AccountId' is not a relationship name on Contact"):
        validator.validate("SELECT AccountId.Name FROM Contact")


def test_bad_child_relationship_name(validator):
    with pytest.raises(SoqlValidationError, match="not a child relationship of Account.*Contacts"):
        validator.validate("SELECT Id, (SELECT Id FROM Contact) FROM Account")


def test_field_checked_inside_subqueries(validator):
    with pytest.raises(SoqlValidationError, match="Field 'Lastname2' does not exist on Contact"):
        validator.validate("SELECT Id, (SELECT Lastname2 FROM Contacts) FROM Account")
    with pytest.raises(SoqlValidationError, match="does not exist on Opportunity"):
        validator.validate("SELECT Id FROM Account WHERE Id IN (SELECT AccountId FROM Opportunity WHERE Bogus = 1)")
