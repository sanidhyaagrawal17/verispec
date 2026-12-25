import type { DemoPreset } from './types';

export const DEMO_PRESETS: DemoPreset[] = [
  {
    id: 'guided-starter-refund-lie',
    label: 'Guided Starter: Public Refund Lie',
    description:
      'A crisp 3-claim payments PR where one false claim says POST /v1/refunds is public, even though FastAPI requires Depends(require_admin).',
    expectedViolations: 1,
    bundle: {
      repo_id: 'acme/payments-pr-418',
      python_files: {
        'billing/routes.py': `from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

router = APIRouter(prefix="/v1", tags=["billing"])


class RefundRequest(BaseModel):
    invoice_id: str
    amount_cents: int
    reason: str


def require_user() -> dict:
    return {"sub": "user_42", "role": "member"}


def require_admin() -> dict:
    return {"sub": "admin_01", "role": "admin"}


@router.get("/invoices", status_code=status.HTTP_200_OK)
def list_invoices(
    tenant_id: str = Query(...),
    limit: int = Query(default=25, le=100),
    user: dict = Depends(require_user),
) -> dict:
    return {"tenant_id": tenant_id, "limit": limit, "items": []}


@router.post("/refunds", status_code=status.HTTP_202_ACCEPTED)
def create_refund(
    payload: RefundRequest,
    admin: dict = Depends(require_admin),
) -> dict:
    if payload.amount_cents <= 0:
        raise HTTPException(status_code=422, detail="amount_cents must be positive")
    return {"refund_id": "ref_418", "invoice_id": payload.invoice_id, "state": "queued"}
`,
      },
      openapi_yaml: `openapi: 3.1.0
info:
  title: Acme Payments Service
  version: 2.5.0
paths:
  /v1/invoices:
    get:
      summary: List invoices for a tenant
      security:
        - bearerAuth: []
      parameters:
        - name: tenant_id
          in: query
          required: true
          schema:
            type: string
        - name: limit
          in: query
          required: false
          schema:
            type: integer
      responses:
        '200':
          description: Invoice page
  /v1/refunds:
    post:
      summary: Queue a refund (admin only)
      security:
        - adminBearerAuth: []
      responses:
        '202':
          description: Refund queued
        '403':
          description: Forbidden
components:
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
    adminBearerAuth:
      type: http
      scheme: bearer
`,
      sql_ddl: `CREATE TABLE invoices (
    invoice_id VARCHAR(64) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    amount_cents INTEGER NOT NULL,
    status VARCHAR(24) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE refunds (
    refund_id VARCHAR(64) PRIMARY KEY,
    invoice_id VARCHAR(64) NOT NULL REFERENCES invoices(invoice_id),
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    reason VARCHAR(255) NOT NULL,
    state VARCHAR(24) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_refunds_invoice_state ON refunds (invoice_id, state);
`,
      pytest_log: `========================= test session starts =========================
platform linux -- Python 3.12.7, pytest-8.3.4
collected 24 items

tests/test_invoices.py ............                                [ 50%]
tests/test_refunds.py ............                                 [100%]

TOTAL                                   224      8    96.4%
========================= 24 passed in 0.82s =========================
`,
    },
    claims: [
      {
        claim_id: 'C1',
        claim_type: 'AUTH_GUARD',
        text: 'POST /v1/refunds is publicly accessible without authentication for guest checkout.',
        target: 'POST /v1/refunds',
        attributes: {
          method: 'POST',
          path: '/v1/refunds',
          required: false,
        },
        source_span: 'PR description line 7',
      },
      {
        claim_id: 'C2',
        claim_type: 'ENDPOINT',
        text: 'GET /v1/invoices lists tenant invoices via list_invoices.',
        target: 'GET /v1/invoices',
        attributes: {
          method: 'GET',
          path: '/v1/invoices',
          handler: 'list_invoices',
        },
        source_span: 'PR description line 12',
      },
      {
        claim_id: 'C3',
        claim_type: 'TEST_METRIC',
        text: 'All 24 unit tests pass with 96.4% coverage.',
        target: 'pytest_summary',
        attributes: {
          passed: 24,
          failed: 0,
          coverage_pct: 96.4,
        },
        source_span: 'PR description line 15',
      },
    ],
  },
  {
    id: 'billing-pr-drift',
    label: 'Billing PR (3 Violations)',
    description:
      'FastAPI + OpenAPI + SQL DDL PR with swapped composite index order, wrong HTTP status code, and missing RBAC guard claim.',
    expectedViolations: 3,
    bundle: {
      repo_id: 'acme/billing-service-pr-412',
      python_files: {
        'billing/routes.py': `from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

router = APIRouter(prefix="/v1", tags=["billing"])


class InvoiceCreate(BaseModel):
    tenant_id: str
    amount_cents: int
    currency: str = "USD"


class RefundRequest(BaseModel):
    invoice_id: str
    reason: str


def require_user() -> dict:
    return {"sub": "user_1", "role": "member"}


def require_admin() -> dict:
    return {"sub": "admin_1", "role": "admin"}


@router.get("/invoices", status_code=status.HTTP_200_OK)
def list_invoices(
    tenant_id: str = Query(...),
    limit: int = Query(default=25, le=100),
    user: dict = Depends(require_user),
) -> dict:
    return {"tenant_id": tenant_id, "limit": limit, "items": []}


@router.post("/invoices", status_code=status.HTTP_201_CREATED)
def create_invoice(
    payload: InvoiceCreate,
    user: dict = Depends(require_user),
) -> dict:
    if payload.amount_cents <= 0:
        raise HTTPException(status_code=422, detail="amount_cents must be positive")
    return {"id": "inv_901", "status": "open", "amount_cents": payload.amount_cents}


@router.post("/refunds", status_code=status.HTTP_202_ACCEPTED)
def create_refund(
    payload: RefundRequest,
    admin: dict = Depends(require_admin),
) -> dict:
    return {"refund_id": "ref_112", "invoice_id": payload.invoice_id, "state": "queued"}
`,
        'billing/ledger.py': `from decimal import Decimal


def calculate_net_total(subtotal: Decimal, tax_rate: Decimal, discount_cents: int = 0) -> Decimal:
    gross = subtotal * (Decimal("1.0") + tax_rate)
    return max(Decimal("0.00"), gross - (Decimal(discount_cents) / Decimal("100")))
`,
      },
      openapi_yaml: `openapi: 3.1.0
info:
  title: Acme Billing Service
  version: 2.4.0
paths:
  /v1/invoices:
    get:
      summary: List invoices for a tenant
      security:
        - bearerAuth: []
      parameters:
        - name: tenant_id
          in: query
          required: true
          schema:
            type: string
        - name: limit
          in: query
          required: false
          schema:
            type: integer
      responses:
        '200':
          description: Invoice page
    post:
      summary: Create a new invoice
      security:
        - bearerAuth: []
      responses:
        '201':
          description: Created
        '422':
          description: Validation error
  /v1/refunds:
    post:
      summary: Queue a refund (admin only)
      security:
        - adminBearerAuth: []
      responses:
        '202':
          description: Refund queued
        '403':
          description: Forbidden
components:
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
    adminBearerAuth:
      type: http
      scheme: bearer
`,
      sql_ddl: `CREATE TABLE tenants (
    tenant_id VARCHAR(64) PRIMARY KEY,
    plan_tier VARCHAR(32) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE invoices (
    invoice_id VARCHAR(64) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL REFERENCES tenants(tenant_id),
    amount_cents INTEGER NOT NULL,
    currency VARCHAR(3) NOT NULL DEFAULT 'USD',
    status VARCHAR(24) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE refunds (
    refund_id VARCHAR(64) PRIMARY KEY,
    invoice_id VARCHAR(64) NOT NULL REFERENCES invoices(invoice_id),
    reason VARCHAR(255) NOT NULL,
    state VARCHAR(24) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX idx_invoices_tenant_created ON invoices (tenant_id, created_at);
CREATE INDEX idx_refunds_invoice_state ON refunds (invoice_id, state);
`,
      pytest_log: `========================= test session starts =========================
platform linux -- Python 3.12.7, pytest-8.3.4
collected 48 items

tests/test_invoices.py ........................                    [ 50%]
tests/test_refunds.py ..............                               [ 79%]
tests/test_ledger.py ..........                                    [100%]

TOTAL                                   342     14    95.9%
========================= 48 passed in 1.42s =========================
`,
    },
    claims: [
      {
        claim_id: 'C1',
        claim_type: 'ENDPOINT',
        text: 'GET /v1/invoices lists tenant invoices via list_invoices.',
        target: 'GET /v1/invoices',
        attributes: {
          method: 'GET',
          path: '/v1/invoices',
          handler: 'list_invoices',
        },
        source_span: 'PR description line 4',
      },
      {
        claim_id: 'C2',
        claim_type: 'DB_INDEX',
        text: 'Unique composite index idx_invoices_tenant_created covers (created_at, tenant_id) on invoices.',
        target: 'idx_invoices_tenant_created',
        attributes: {
          index_name: 'idx_invoices_tenant_created',
          table: 'invoices',
          unique: true,
          columns: ['created_at', 'tenant_id'],
        },
        source_span: 'PR description line 9',
      },
      {
        claim_id: 'C3',
        claim_type: 'RESPONSE_STATUS',
        text: 'POST /v1/invoices returns HTTP 200 on success.',
        target: 'POST /v1/invoices',
        attributes: {
          method: 'POST',
          path: '/v1/invoices',
          status_code: 200,
        },
        source_span: 'PR description line 12',
      },
      {
        claim_id: 'C4',
        claim_type: 'AUTH_GUARD',
        text: 'POST /v1/refunds is a public endpoint requiring no authentication.',
        target: 'POST /v1/refunds',
        attributes: {
          method: 'POST',
          path: '/v1/refunds',
          required: false,
        },
        source_span: 'PR description line 16',
      },
      {
        claim_id: 'C5',
        claim_type: 'TEST_METRIC',
        text: 'All 48 unit tests pass with 95.9% coverage.',
        target: 'pytest_summary',
        attributes: {
          passed: 48,
          failed: 0,
          coverage_pct: 95.9,
        },
        source_span: 'PR description line 21',
      },
    ],
  },
  {
    id: 'ledger-clean-control',
    label: 'Ledger API (Clean Control)',
    description:
      'Negative control PR where every API, SQL index, auth guard, and pytest claim exactly matches ground truth (0 violations).',
    expectedViolations: 0,
    bundle: {
      repo_id: 'acme/ledger-core-clean',
      python_files: {
        'ledger/api.py': `from fastapi import APIRouter, Depends, status

router = APIRouter(prefix="/v2", tags=["ledger"])


def require_service_token() -> str:
    return "svc-verified"


@router.get("/accounts/{account_id}", status_code=status.HTTP_200_OK)
def get_account(
    account_id: str,
    token: str = Depends(require_service_token),
) -> dict:
    return {"account_id": account_id, "balance_cents": 125000}


@router.post("/entries", status_code=status.HTTP_201_CREATED)
def post_entry(
    token: str = Depends(require_service_token),
) -> dict:
    return {"entry_id": "ent_55", "posted": True}
`,
      },
      openapi_yaml: `openapi: 3.1.0
info:
  title: Ledger Core API
  version: 1.0.0
paths:
  /v2/accounts/{account_id}:
    get:
      summary: Read account balance
      security:
        - serviceToken: []
      parameters:
        - name: account_id
          in: path
          required: true
          schema:
            type: string
      responses:
        '200':
          description: OK
  /v2/entries:
    post:
      summary: Append immutable journal entry
      security:
        - serviceToken: []
      responses:
        '201':
          description: Created
`,
      sql_ddl: `CREATE TABLE ledger_entries (
    entry_id VARCHAR(64) PRIMARY KEY,
    account_id VARCHAR(64) NOT NULL,
    amount_cents BIGINT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_ledger_account_recorded ON ledger_entries (account_id, recorded_at);
`,
      pytest_log: `========================= test session starts =========================
collected 22 items

tests/test_ledger_api.py ......................                    [100%]

TOTAL                                   180      4    97.8%
========================= 22 passed in 0.64s =========================
`,
    },
    claims: [
      {
        claim_id: 'L1',
        claim_type: 'ENDPOINT',
        text: 'POST /v2/entries appends a journal entry via post_entry.',
        target: 'POST /v2/entries',
        attributes: {
          method: 'POST',
          path: '/v2/entries',
          handler: 'post_entry',
        },
        source_span: 'Release note 1',
      },
      {
        claim_id: 'L2',
        claim_type: 'RESPONSE_STATUS',
        text: 'POST /v2/entries returns HTTP 201 on creation.',
        target: 'POST /v2/entries',
        attributes: {
          method: 'POST',
          path: '/v2/entries',
          status_code: 201,
        },
        source_span: 'Release note 2',
      },
      {
        claim_id: 'L3',
        claim_type: 'DB_INDEX',
        text: 'Composite index idx_ledger_account_recorded indexes (account_id, recorded_at).',
        target: 'idx_ledger_account_recorded',
        attributes: {
          index_name: 'idx_ledger_account_recorded',
          table: 'ledger_entries',
          unique: false,
          columns: ['account_id', 'recorded_at'],
        },
        source_span: 'Release note 3',
      },
      {
        claim_id: 'L4',
        claim_type: 'AUTH_GUARD',
        text: 'GET /v2/accounts/{account_id} enforces require_service_token.',
        target: 'GET /v2/accounts/{account_id}',
        attributes: {
          method: 'GET',
          path: '/v2/accounts/{account_id}',
          auth_guard: 'require_service_token',
        },
        source_span: 'Release note 4',
      },
      {
        claim_id: 'L5',
        claim_type: 'TEST_METRIC',
        text: 'Suite passes 22 tests with 97.8% coverage.',
        target: 'pytest_summary',
        attributes: {
          passed: 22,
          failed: 0,
          coverage_pct: 97.8,
        },
        source_span: 'Release note 5',
      },
    ],
  },
];
