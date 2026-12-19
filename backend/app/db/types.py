from decimal import Decimal, InvalidOperation
from typing import Any

from sqlalchemy import String
from sqlalchemy.types import TypeDecorator


class ExactDecimalString(TypeDecorator[Decimal]):
    """Store decimal values as strings so SQLite never converts them to floats."""

    impl = String(64)
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, float):
            raise TypeError("Financial values must not be provided as floats.")
        try:
            decimal_value = value if isinstance(value, Decimal) else Decimal(value)
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError("Value must be a valid decimal number.") from exc
        if not decimal_value.is_finite():
            raise ValueError("Decimal values must be finite.")
        return format(decimal_value, "f")

    def process_result_value(self, value: str | None, dialect: Any) -> Decimal | None:
        if value is None:
            return None
        return Decimal(value)
