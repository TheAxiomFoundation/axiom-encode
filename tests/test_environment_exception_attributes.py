"""Check synthetic source with the environment guard without running it."""

import pytest

from tests.test_environment_assertions import environment_leaks

FIELDS = ("args", "__notes__", "__cause__", "__context__")


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("read", [False, True])
def test_plain_attribute(field: str, read: bool) -> None:
    source = f"""import os
class C:
    pass

def test_value():
    obj = C()
    obj.{field} = (os.environ,)
    assert {"obj." + field if read else "obj"} is None
"""
    assert environment_leaks(source) == ([8] if read else [])


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("read", [False, True])
def test_plain_method(field: str, read: bool) -> None:
    source = f"""import os
class Base:
    def fill(self):
        self.{field} = (os.environ,)
        return self

class C(Base):
    pass

def test_value():
    obj = C().fill()
    assert {"obj." + field if read else "obj"} is None
"""
    assert environment_leaks(source) == ([12] if read else [])


@pytest.mark.parametrize("field", FIELDS)
def test_plain_init(field: str) -> None:
    source = f"""import os
class C:
    def __init__(self):
        self.{field} = (os.environ,)

def test_value():
    assert C() is None
"""
    assert environment_leaks(source) == []


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize(
    "receiver", ["Exception()", "Child()", "unknown()", "C() if flag else Child()"]
)
def test_possible_exception(field: str, receiver: str) -> None:
    source = f"""import os
class C:
    pass
class Parent(Exception):
    pass
class Child(Parent):
    pass

def test_value():
    obj = {receiver}
    obj.{field} = (os.environ,)
    assert obj is None
"""
    assert environment_leaks(source) == [12]
    assert environment_leaks(source.replace("os.environ", "1")) == []


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("base", ["Exception", "object"])
def test_exception_method(field: str, base: str) -> None:
    source = f"""import os
class Base({base}):
    def fill(self):
        self.{field} = (os.environ,)
        return self

class Failure({"Base, Exception" if base == "object" else "Base"}):
    pass

def test_value():
    assert Failure().fill() is None
"""
    assert environment_leaks(source) == [3, 11]


def test_unbound_method_can_receive_an_exception() -> None:
    source = """import os
class C:
    def fill(self):
        self.args = (os.environ,)
        return self

def test_value():
    C.fill(Exception())
"""
    assert environment_leaks(source) == [3]


@pytest.mark.parametrize("field", FIELDS)
def test_repr_reads_attribute(field: str) -> None:
    source = f"""import os
class C:
    def __repr__(self):
        return repr(self.{field})

def test_value():
    obj = C()
    obj.{field} = (os.environ,)
    assert obj is None
"""
    assert environment_leaks(source) == [9]
