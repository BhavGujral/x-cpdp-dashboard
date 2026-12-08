
from __future__ import annotations

import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd


FEATURES = [
    "wmc", "dit", "noc", "cbo", "rfc",
    "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam",
    "ic", "cbm", "amc", "max_cc", "avg_cc",
]

CLASS_PATTERN = re.compile(
    r"\b(class|interface|enum|record)\s+([A-Za-z_$][\w$]*)"
    r"(?:\s+extends\s+([\w.$]+))?"
    r"(?:\s+implements\s+([\w.$,\s]+))?"
)

METHOD_PATTERN = re.compile(
    r"(?:(public|protected|private)\s+)?"
    r"(?:(?:static|final|abstract|synchronized|native|default)\s+)*"
    r"[\w$<>\[\].?,]+\s+"
    r"([A-Za-z_$][\w$]*)\s*"
    r"\(([^()]*)\)\s*(?:throws\s+[\w$.,\s]+)?\{"
)

FIELD_PATTERN = re.compile(
    r"(?m)^\s*(public|protected|private)?\s*"
    r"(?:(?:static|final|transient|volatile)\s+)*"
    r"([\w$<>\[\].?]+)\s+([A-Za-z_$][\w$]*)\s*"
    r"(?:=[^;]*)?;"
)


def clean_java(source: str) -> str:
    """Remove comments and string/character contents for simple parsing."""
    pattern = re.compile(
        r'//[^\n]*|/\*.*?\*/|"""[\s\S]*?"""|"(?:\\.|[^"\\])*"|'
        r"'(?:\\.|[^'\\])*'",
        re.DOTALL,
    )
    return pattern.sub(" ", source)


def matching_brace(text: str, opening: int) -> int:
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return -1


def method_details(body: str):
    methods = []
    for match in METHOD_PATTERN.finditer(body):
        opening = body.find("{", match.start(), match.end())
        closing = matching_brace(body, opening)
        if closing < 0:
            continue

        method_body = body[opening + 1:closing]
        params = match.group(3).strip()
        parameter_types = []

        if params:
            for parameter in params.split(","):
                parts = parameter.strip().split()
                if len(parts) >= 2:
                    parameter_types.append(parts[-2].replace("...", "[]"))

        branches = len(re.findall(
            r"\b(if|for|while|case|catch)\b|&&|\|\||\?",
            method_body,
        ))
        complexity = 1 + branches
        method_loc = sum(
            bool(line.strip()) for line in method_body.splitlines()
        )

        methods.append({
            "name": match.group(2),
            "visibility": match.group(1) or "package",
            "params": parameter_types,
            "complexity": complexity,
            "loc": method_loc,
            "fields": set(),
            "body": method_body,
        })

    return methods


def extract_classes_from_file(path: Path, source: str):
    cleaned = clean_java(source)
    package_match = re.search(
        r"\bpackage\s+([\w.]+)\s*;", cleaned
    )
    package = package_match.group(1) if package_match else ""

    imports = set(re.findall(
        r"\bimport\s+(?:static\s+)?([\w.]+)\s*;",
        cleaned,
    ))

    classes = []

    for match in CLASS_PATTERN.finditer(cleaned):
        opening = cleaned.find("{", match.end())
        if opening < 0:
            continue

        closing = matching_brace(cleaned, opening)
        if closing < 0:
            continue

        name = match.group(2)
        body = cleaned[opening + 1:closing]
        parent = match.group(3) or ""
        interfaces = match.group(4) or ""

        methods = method_details(body)

        # Remove method bodies before identifying fields.
        field_text = body
        for method_match in reversed(list(METHOD_PATTERN.finditer(body))):
            method_open = body.find("{", method_match.start(), method_match.end())
            method_close = matching_brace(body, method_open)
            if method_close >= 0:
                field_text = (
                    field_text[:method_match.start()]
                    + " "
                    + field_text[method_close + 1:]
                )

        fields = []
        for field_match in FIELD_PATTERN.finditer(field_text):
            fields.append({
                "visibility": field_match.group(1) or "package",
                "type": field_match.group(2),
                "name": field_match.group(3),
            })

        for method in methods:
            method["fields"] = {
                field["name"]
                for field in fields
                if re.search(
                    rf"\b{re.escape(field['name'])}\b",
                    method["body"],
                )
            }

        classes.append({
            "class_name": f"{package}.{name}" if package else name,
            "simple_name": name,
            "source_file": str(path),
            "parent": parent.split(".")[-1],
            "interfaces": [
                item.strip().split(".")[-1]
                for item in interfaces.split(",")
                if item.strip()
            ],
            "imports": imports,
            "methods": methods,
            "fields": fields,
            "body": body,
            "loc": sum(bool(line.strip()) for line in source.splitlines()),
        })

    return classes


def calculate_metrics(classes):
    known_classes = {item["simple_name"] for item in classes}
    parent_map = {
        item["simple_name"]: item["parent"]
        for item in classes
    }

    children = Counter()
    for item in classes:
        if item["parent"] in known_classes:
            children[item["parent"]] += 1

    incoming = Counter()
    outgoing = {}

    for item in classes:
        dependencies = set()
        text = item["body"]

        for other in known_classes:
            if other != item["simple_name"] and re.search(
                rf"\b{re.escape(other)}\b", text
            ):
                dependencies.add(other)

        if item["parent"] in known_classes:
            dependencies.add(item["parent"])

        outgoing[item["simple_name"]] = dependencies
        for dependency in dependencies:
            incoming[dependency] += 1

    rows = []

    for item in classes:
        methods = item["methods"]
        fields = item["fields"]
        method_count = len(methods)
        field_count = len(fields)

        method_complexities = [
            method["complexity"] for method in methods
        ]
        method_locs = [method["loc"] for method in methods]

        # Field-sharing approximation for LCOM.
        pairs = [
            (methods[i], methods[j])
            for i in range(method_count)
            for j in range(i + 1, method_count)
        ]
        disjoint_pairs = sum(
            1 for first, second in pairs
            if not (first["fields"] & second["fields"])
        )
        lcom = max(0, disjoint_pairs - (len(pairs) - disjoint_pairs))

        field_usage = [
            sum(field["name"] in method["fields"] for method in methods)
            for field in fields
        ]

        if method_count > 1 and field_count:
            lcom3 = (
                method_count
                - sum(field_usage) / field_count
            ) / (method_count - 1)
            lcom3 = max(0.0, lcom3)
        else:
            lcom3 = 0.0

        private_fields = sum(
            field["visibility"] in ("private", "protected")
            for field in fields
        )

        public_methods = sum(
            method["visibility"] in ("public", "protected")
            for method in methods
        )

        own_types = {
            field["type"].split(".")[-1].replace("[]", "")
            for field in fields
        }
        moa = sum(
            field_type in known_classes
            for field_type in own_types
        )

        parameter_type_count = sum(
            len(method["params"]) for method in methods
        )
        distinct_parameter_types = len({
            parameter
            for method in methods
            for parameter in method["params"]
        })

        cam = (
            parameter_type_count / (method_count * max(1, distinct_parameter_types))
            if method_count else 0.0
        )

        parent = item["parent"]
        dit = 1
        visited = set()
        while parent in parent_map and parent not in visited:
            visited.add(parent)
            dit += 1
            parent = parent_map[parent]

        dependency_count = len(outgoing[item["simple_name"]])
        imported_types = {
            imported.split(".")[-1]
            for imported in item["imports"]
        }
        external_import_count = sum(
            1 for imported in imported_types
            if imported not in known_classes
        )

        # Count method calls as a rough response-set estimate.
        calls = set(re.findall(
            r"\b([A-Za-z_$][\w$]*)\s*\(",
            item["body"],
        ))
        calls -= {method["name"] for method in methods}

        rfc = method_count + len(calls)
        wmc = sum(method_complexities)

        rows.append({
            "class_name": item["class_name"],
            "source_file": item["source_file"],
            "wmc": wmc,
            "dit": dit,
            "noc": children[item["simple_name"]],
            "cbo": dependency_count + external_import_count,
            "rfc": rfc,
            "lcom": lcom,
            "ca": incoming[item["simple_name"]],
            "ce": dependency_count,
            "npm": public_methods,
            "lcom3": lcom3,
            "loc": item["loc"],
            "dam": private_fields / field_count if field_count else 0.0,
            "moa": moa,
            "mfa": 1.0 if item["parent"] else 0.0,
            "cam": cam,
            "ic": 1 if item["parent"] else 0,
            "cbm": len([
                method for method in methods
                if re.search(
                    rf"\b{re.escape(item['parent'])}\s*\.\s*"
                    rf"{re.escape(method['name'])}\b",
                    item["body"],
                )
            ]) if item["parent"] else 0,
            "amc": (
                sum(method_locs) / method_count
                if method_count else 0.0
            ),
            "max_cc": max(method_complexities, default=0),
            "avg_cc": (
                sum(method_complexities) / method_count
                if method_count else 0.0
            ),
        })

    return pd.DataFrame(rows)


def extract_java_project(zip_path, max_files=5000, max_uncompressed_mb=200):
    zip_path = Path(zip_path)

    if not zipfile.is_zipfile(zip_path):
        raise ValueError("Please upload a valid ZIP file.")

    all_classes = []
    total_size = 0
    java_files = 0

    with zipfile.ZipFile(zip_path) as archive:
        members = [
            item for item in archive.infolist()
            if item.filename.lower().endswith(".java")
            and not item.is_dir()
        ]

        if len(members) > max_files:
            raise ValueError(f"ZIP contains more than {max_files} Java files.")

        for member in members:
            # Prevent unsafe paths and oversized archives.
            if Path(member.filename).is_absolute() or ".." in Path(member.filename).parts:
                continue

            total_size += member.file_size
            if total_size > max_uncompressed_mb * 1024 * 1024:
                raise ValueError("Uncompressed Java source exceeds size limit.")

            source = archive.read(member).decode("utf-8", errors="replace")
            classes = extract_classes_from_file(
                Path(member.filename), source
            )
            all_classes.extend(classes)
            java_files += 1

    if not all_classes:
        raise ValueError("No Java classes could be identified in this ZIP.")

    result = calculate_metrics(all_classes)
    result = result[["class_name", "source_file"] + FEATURES]

    if result.empty or result[FEATURES].isna().any().any():
        raise ValueError("Metric extraction produced invalid results.")

    return result, {
        "java_files": java_files,
        "classes_found": len(result),
        "metric_columns": FEATURES,
        "metric_status": "heuristic estimates; not benchmark-equivalent",
    }
