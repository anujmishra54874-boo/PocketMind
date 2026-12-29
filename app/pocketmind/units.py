"""Offline unit conversion."""
from __future__ import annotations

# canonical name: (kind, size in the base unit, extra spellings)
_TABLE = {
    "mm": ("length", 0.001, "millimeter millimetre millimeters millimetres"),
    "cm": ("length", 0.01, "centimeter centimetre centimeters centimetres cms"),
    "m": ("length", 1.0, "meter metre meters metres"),
    "km": ("length", 1000.0, "kilometer kilometre kilometers kilometres kms"),
    "inch": ("length", 0.0254, "inches"),
    "ft": ("length", 0.3048, "foot feet"),
    "yd": ("length", 0.9144, "yard yards"),
    "mile": ("length", 1609.344, "miles mi"),
    "mg": ("mass", 1e-6, "milligram milligrams"),
    "g": ("mass", 0.001, "gram grams gm gms"),
    "kg": ("mass", 1.0, "kilogram kilograms kilo kilos kgs"),
    "tonne": ("mass", 1000.0, "tonnes ton tons"),
    "oz": ("mass", 0.028349523125, "ounce ounces"),
    "lb": ("mass", 0.45359237, "lbs pound pounds"),
    "ml": ("volume", 0.001, "milliliter millilitre milliliters millilitres"),
    "l": ("volume", 1.0, "liter litre liters litres ltr"),
    "tsp": ("volume", 0.00492892159375, "teaspoon teaspoons"),
    "tbsp": ("volume", 0.01478676478125, "tablespoon tablespoons"),
    "cup": ("volume", 0.2365882365, "cups"),
    "pint": ("volume", 0.473176473, "pints"),
    "gallon": ("volume", 3.785411784, "gallons"),
    "bit": ("data", 0.125, "bits"),
    "byte": ("data", 1.0, "bytes"),
    "kb": ("data", 1024.0, "kilobyte kilobytes"),
    "mb": ("data", 1024.0 ** 2, "megabyte megabytes"),
    "gb": ("data", 1024.0 ** 3, "gigabyte gigabytes"),
    "tb": ("data", 1024.0 ** 4, "terabyte terabytes"),
    "millisecond": ("time", 0.001, "milliseconds ms"),
    "second": ("time", 1.0, "seconds sec secs s"),
    "minute": ("time", 60.0, "minutes min mins"),
    "hour": ("time", 3600.0, "hours hr hrs h"),
    "day": ("time", 86400.0, "days"),
    "week": ("time", 604800.0, "weeks"),
    "m/s": ("speed", 1.0, "mps"),
    "km/h": ("speed", 1 / 3.6, "kmph kph"),
    "mph": ("speed", 0.44704, ""),
    "knot": ("speed", 0.514444444, "knots"),
    "sq m": ("area", 1.0, "m2 sqm"),
    "sq km": ("area", 1e6, "km2"),
    "sq ft": ("area", 0.09290304, "ft2 sqft"),
    "acre": ("area", 4046.8564224, "acres"),
    "hectare": ("area", 10000.0, "hectares ha"),
    "c": ("temperature", 0, "celsius centigrade \u00b0c"),
    "f": ("temperature", 0, "fahrenheit \u00b0f"),
    "k": ("temperature", 0, "kelvin"),
}
_ALIASES = {}
for _name, (_kind, _size, _others) in _TABLE.items():
    for _alias in [_name, *_others.split()]:
        _ALIASES[_alias] = _name
for _plural in ("square meter", "square meters", "square metre", "square metres"):
    _ALIASES[_plural] = "sq m"
for _plural in ("square foot", "square feet"):
    _ALIASES[_plural] = "sq ft"
for _plural in ("square kilometer", "square kilometers", "square kilometre", "square kilometres"):
    _ALIASES[_plural] = "sq km"


def unit_name(word: str) -> str | None:
    word = " ".join(word.lower().replace("degrees", "").replace("degree", "").split()).rstrip(".")
    return _ALIASES.get(word)


def convert(value: float, source: str, target: str) -> float:
    a, b = unit_name(source), unit_name(target)
    if a is None or b is None:
        raise ValueError(f"I do not know the unit '{source if a is None else target}'.")
    kind_a, kind_b = _TABLE[a][0], _TABLE[b][0]
    if kind_a != kind_b:
        raise ValueError(f"I cannot turn {kind_a} into {kind_b}.")
    if kind_a == "temperature":
        celsius = value if a == "c" else (value - 32) * 5 / 9 if a == "f" else value - 273.15
        return celsius if b == "c" else celsius * 9 / 5 + 32 if b == "f" else celsius + 273.15
    return value * _TABLE[a][1] / _TABLE[b][1]


def pretty(name: str) -> str:
    return {"c": "\u00b0C", "f": "\u00b0F", "k": "K", "l": "L", "kb": "KB", "mb": "MB", "gb": "GB", "tb": "TB"}.get(name, name)
