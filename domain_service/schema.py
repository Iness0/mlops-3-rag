from sqlalchemy import JSON, Column, MetaData, Table, Text

metadata = MetaData()
identities = Table("identities",metadata,Column("user_id",Text,primary_key=True),
    Column("tenant_id",Text,nullable=False),Column("role",Text,nullable=False))
accounts = Table("accounts",metadata,Column("tenant_id",Text,primary_key=True),Column("data",JSON,nullable=False))
service_statuses = Table("service_statuses",metadata,Column("service_id",Text,primary_key=True),
    Column("region",Text,primary_key=True),Column("data",JSON,nullable=False))
tickets = Table("tickets",metadata,Column("ticket_id",Text,primary_key=True),Column("user_id",Text,nullable=False),
    Column("tenant_id",Text,nullable=False),Column("data",JSON,nullable=False))
idempotency = Table("idempotency",metadata,Column("user_id",Text,primary_key=True),Column("key",Text,primary_key=True),
    Column("payload_hash",Text,nullable=False),Column("ticket_id",Text,nullable=False))
injected_faults = Table("injected_faults",metadata,Column("name",Text,primary_key=True))
