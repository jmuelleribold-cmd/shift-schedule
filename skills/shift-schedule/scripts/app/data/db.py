"""The base of the app's tables. The skill keeps no database: shiftskill/payload.py makes one in
memory for each solve."""
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
