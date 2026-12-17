from sqlalchemy.ext.compiler import compiles
from sqlalchemy.schema import CreateColumn, DDLElement


class AddColumn(DDLElement):
    def __init__(self, table, column):
        self.table, self.column = table, column


@compiles(AddColumn)
def compile_add_column(element, compiler, **kw):
    return "ALTER TABLE " + compiler.preparer.format_table(element.table) + " ADD COLUMN " + compiler.process(CreateColumn(element.column))


class DatabaseDDL(DDLElement):
    def __init__(self, name, template=None, drop=False):
        self.name, self.template, self.drop = name, template, drop


@compiles(DatabaseDDL, "postgresql")
def compile_database(element, compiler, **kw):
    quote = compiler.preparer.quote_identifier
    if element.drop:
        return "DROP DATABASE IF EXISTS " + quote(element.name) + " WITH (FORCE)"
    return "CREATE DATABASE " + quote(element.name) + (" TEMPLATE " + quote(element.template) if element.template else "")
