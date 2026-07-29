"""Synthetic test data generator for invoice reconciliation evaluation.

Ported from v01 `evaluation/data/synthetic_generator.py` and **extended to
generate the database seed SQL from the same source as ground_truth.json** —
fixing the drift risk flagged in the inventory (v01's hand-written
``invoiceline_seed.sql`` could diverge from the ground truth over time).

One generation run now produces, atomically and from one dataset:
- ``vendor_invoice_XXX.xlsx``  — vendor files the pipeline ingests
- ``ground_truth.json``        — expected totals/status/discrepancies
- ``system_data.json``         — the system-of-record rows (for inspection)
- ``invoiceline_seed.sql``     — INSERTs for the ``invoiceline`` table,
                                 derived from exactly the same system rows

``scripts/seed_db.py`` calls :func:`generate_seed`.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "test_cases"
DEFAULT_RANDOM_SEED = 20260729  # deterministic by default — reproducible seeds


class TestCaseType(Enum):
    """Types of test cases for evaluation."""

    PERFECT_MATCH = "perfect_match"
    MISSING_TRACKING = "missing_tracking"
    DUPLICATE_ENTRIES = "duplicate_entries"
    AMOUNT_MISMATCH = "amount_mismatch"
    FAILED_INVOICES = "failed_invoices"
    COMPLEX_SCENARIO = "complex_scenario"


@dataclass
class GroundTruth:
    """Ground truth data for a test case."""

    invoice_id: str
    expected_status: str  # MATCH or MISMATCH
    expected_excel_total: float
    expected_system_total: float
    expected_discrepancies: dict[str, int]
    expected_issues: list[str]
    expected_root_causes: list[str]


class SyntheticDataGenerator:
    """Generator for synthetic invoice reconciliation test data."""

    def __init__(self, random_seed: int | None = DEFAULT_RANDOM_SEED) -> None:
        if random_seed is not None:
            random.seed(random_seed)
        self.charge_types = ["SHIPPING", "FUEL", "HANDLING", "INSURANCE", "TAX"]
        self.vendor_names = ["FastFreight Co", "ParcelPro Ltd", "ShipRight Inc"]
        self.status_messages = [
            "DELIVERED",
            "IN_TRANSIT",
            "PROCESSING_ERROR",
            "INVALID_ADDRESS",
            "PAYMENT_FAILED",
            "CUSTOMS_HOLD",
        ]

    # ------------------------------------------------------------------
    # Suite generation (v01 logic)
    # ------------------------------------------------------------------

    def generate_test_suite(
        self, num_cases_per_type: int = 10
    ) -> tuple[list[dict], list[GroundTruth]]:
        """Generate a complete test suite with all scenario types."""
        test_data: list[dict] = []
        ground_truths: list[GroundTruth] = []

        for case_type in TestCaseType:
            for i in range(num_cases_per_type):
                case_id = f"{case_type.value}_{i + 1:03d}"
                data, truth = self._generate_case(case_id, case_type)
                test_data.extend(data)
                ground_truths.append(truth)

        return test_data, ground_truths

    def _generate_case(
        self, case_id: str, case_type: TestCaseType
    ) -> tuple[list[dict], GroundTruth]:
        base = self._generate_base_invoice(case_id)
        creators = {
            TestCaseType.PERFECT_MATCH: self._create_perfect_match,
            TestCaseType.MISSING_TRACKING: self._create_missing_tracking,
            TestCaseType.DUPLICATE_ENTRIES: self._create_duplicate_entries,
            TestCaseType.AMOUNT_MISMATCH: self._create_amount_mismatch,
            TestCaseType.FAILED_INVOICES: self._create_failed_invoices,
            TestCaseType.COMPLEX_SCENARIO: self._create_complex_scenario,
        }
        return creators[case_type](case_id, base)

    def _generate_base_invoice(self, invoice_id: str) -> dict[str, Any]:
        """Generate base invoice data (vendor names added in v02 for vendor stats)."""
        num_lines = random.randint(5, 15)
        lines = []
        for i in range(num_lines):
            lines.append(
                {
                    "TrackingNumber": f"TRK{invoice_id[-3:]}_{i + 1:03d}",
                    "InvoiceNumber": invoice_id,
                    "ChargeType": random.choice(self.charge_types),
                    "ChargeAmount": round(random.uniform(10.0, 500.0), 2),
                    "VendorName": random.choice(self.vendor_names),
                }
            )
        return {
            "invoice_id": invoice_id,
            "lines": lines,
            "total": round(sum(line["ChargeAmount"] for line in lines), 2),
        }

    @staticmethod
    def _system_row(line: dict[str, Any], status: str = "DELIVERED",
                    status_msg: str = "DELIVERED", amount: float | None = None) -> dict:
        return {
            "trackingnumber": line["TrackingNumber"],
            "invoiceid": line["InvoiceNumber"],
            "chargetype": line["ChargeType"],
            "chargeamount": round(amount if amount is not None else line["ChargeAmount"], 2),
            "invoicelinestatus": status,
            "invoicelinestatusmsg": status_msg,
        }

    def _create_perfect_match(self, case_id, base):
        vendor_data = base["lines"]
        system_data = [self._system_row(line) for line in vendor_data]
        truth = GroundTruth(
            invoice_id=case_id,
            expected_status="MATCH",
            expected_excel_total=base["total"],
            expected_system_total=base["total"],
            expected_discrepancies={
                "missing_tracking": 0, "duplicate_tracking": 0,
                "mismatched_invoicelines": 0, "failed_invoicelines": 0,
            },
            expected_issues=[],
            expected_root_causes=[],
        )
        return [{"vendor": vendor_data, "system": system_data}], truth

    def _create_missing_tracking(self, case_id, base):
        vendor_data = base["lines"]
        missing_count = random.randint(2, min(3, len(vendor_data)))
        missing_indices = set(random.sample(range(len(vendor_data)), missing_count))

        system_data, missing_amount = [], 0.0
        for i, line in enumerate(vendor_data):
            if i in missing_indices:
                missing_amount += line["ChargeAmount"]
            else:
                system_data.append(self._system_row(line))

        truth = GroundTruth(
            invoice_id=case_id,
            expected_status="MISMATCH",
            expected_excel_total=base["total"],
            expected_system_total=round(base["total"] - missing_amount, 2),
            expected_discrepancies={
                "missing_tracking": missing_count, "duplicate_tracking": 0,
                "mismatched_invoicelines": 0, "failed_invoicelines": 0,
            },
            expected_issues=["Missing tracking numbers in system"],
            expected_root_causes=["Data sync issue", "Incomplete data transfer"],
        )
        return [{"vendor": vendor_data, "system": system_data}], truth

    def _create_duplicate_entries(self, case_id, base):
        vendor_data = base["lines"]
        duplicate_count = random.randint(1, 2)
        duplicate_indices = set(random.sample(range(len(vendor_data)), duplicate_count))

        system_data = []
        for i, line in enumerate(vendor_data):
            entry = self._system_row(line)
            system_data.append(entry)
            if i in duplicate_indices:
                system_data.append(entry.copy())

        system_total = round(sum(entry["chargeamount"] for entry in system_data), 2)
        truth = GroundTruth(
            invoice_id=case_id,
            expected_status="MISMATCH",
            expected_excel_total=base["total"],
            expected_system_total=system_total,
            expected_discrepancies={
                "missing_tracking": 0, "duplicate_tracking": duplicate_count,
                "mismatched_invoicelines": 0, "failed_invoicelines": 0,
            },
            expected_issues=["Duplicate tracking entries"],
            expected_root_causes=["Data processing error", "System sync issue"],
        )
        return [{"vendor": vendor_data, "system": system_data}], truth

    def _create_amount_mismatch(self, case_id, base):
        vendor_data = base["lines"]
        mismatch_count = random.randint(1, 3)
        mismatch_indices = set(random.sample(range(len(vendor_data)), mismatch_count))

        system_data, system_total = [], 0.0
        for i, line in enumerate(vendor_data):
            amount = line["ChargeAmount"]
            if i in mismatch_indices:
                # keep amounts non-negative (schema CHECK) while creating variance
                amount = max(0.01, amount + random.uniform(-50, 50))
            system_data.append(self._system_row(line, amount=amount))
            system_total += round(amount, 2)

        truth = GroundTruth(
            invoice_id=case_id,
            expected_status="MISMATCH",
            expected_excel_total=base["total"],
            expected_system_total=round(system_total, 2),
            expected_discrepancies={
                "missing_tracking": 0, "duplicate_tracking": 0,
                "mismatched_invoicelines": mismatch_count, "failed_invoicelines": 0,
            },
            expected_issues=["Amount discrepancies"],
            expected_root_causes=["Pricing updates", "Currency conversion errors"],
        )
        return [{"vendor": vendor_data, "system": system_data}], truth

    def _create_failed_invoices(self, case_id, base):
        vendor_data = base["lines"]
        failed_count = random.randint(1, 2)
        failed_indices = set(random.sample(range(len(vendor_data)), failed_count))

        system_data = []
        for i, line in enumerate(vendor_data):
            if i in failed_indices:
                system_data.append(self._system_row(
                    line, status="REJECTED",
                    status_msg=random.choice(
                        ["PAYMENT_FAILED", "INVALID_ADDRESS", "CUSTOMS_HOLD"]
                    ),
                ))
            else:
                system_data.append(self._system_row(line))

        truth = GroundTruth(
            invoice_id=case_id,
            expected_status="MISMATCH",
            expected_excel_total=base["total"],
            expected_system_total=base["total"],
            expected_discrepancies={
                "missing_tracking": 0, "duplicate_tracking": 0,
                "mismatched_invoicelines": 0, "failed_invoicelines": failed_count,
            },
            expected_issues=["Failed invoice processing"],
            expected_root_causes=["Payment issues", "Address validation failed"],
        )
        return [{"vendor": vendor_data, "system": system_data}], truth

    def _create_complex_scenario(self, case_id, base):
        vendor_data = base["lines"]
        system_data: list[dict] = []
        system_total = 0.0
        missing_idx = 0

        for i, line in enumerate(vendor_data):
            if i == missing_idx:
                continue  # missing
            if i == 1:  # duplicate
                entry = self._system_row(line)
                system_data.append(entry)
                system_data.append(entry.copy())
                system_total += line["ChargeAmount"] * 2
            elif i == 2:  # failed
                system_data.append(
                    self._system_row(line, status="REJECTED", status_msg="PAYMENT_FAILED")
                )
                system_total += line["ChargeAmount"]
            else:
                system_data.append(self._system_row(line))
                system_total += line["ChargeAmount"]

        truth = GroundTruth(
            invoice_id=case_id,
            expected_status="MISMATCH",
            expected_excel_total=base["total"],
            expected_system_total=round(system_total, 2),
            expected_discrepancies={
                "missing_tracking": 1, "duplicate_tracking": 1,
                "mismatched_invoicelines": 0, "failed_invoicelines": 1,
            },
            expected_issues=["Missing tracking", "Duplicate entries", "Failed processing"],
            expected_root_causes=[
                "Data sync issues", "System processing errors", "Payment failures"
            ],
        )
        return [{"vendor": vendor_data, "system": system_data}], truth

    # ------------------------------------------------------------------
    # Artifact output (v01 save_test_data + NEW seed SQL from same source)
    # ------------------------------------------------------------------

    @staticmethod
    def build_seed_sql(system_data: list[dict[str, Any]]) -> str:
        """Render the system rows as INSERT statements for ``invoiceline``.

        NEW in v02: the seed SQL comes from exactly the same rows that produce
        ``ground_truth.json``, so seed and ground truth cannot drift.
        """

        def _quote(value: str) -> str:
            return "'" + str(value).replace("'", "''") + "'"

        values = ",\n".join(
            "  ({}, {}, {}, {}, {}, {})".format(
                _quote(row["invoiceid"]),
                _quote(row["trackingnumber"]),
                _quote(row["invoicelinestatus"]),
                _quote(row["invoicelinestatusmsg"]),
                _quote(row["chargetype"]),
                row["chargeamount"],
            )
            for row in system_data
        )
        return (
            "-- Generated by evaluation/data/synthetic_generator.py — do not edit.\n"
            "-- Derived from the SAME dataset as ground_truth.json (no drift).\n"
            "TRUNCATE TABLE invoiceline;\n"
            "INSERT INTO invoiceline "
            "(invoiceid, trackingnumber, invoicelinestatus, invoicelinestatusmsg, "
            "chargetype, chargeamount)\nVALUES\n" + values + ";\n"
        )

    def save_test_data(
        self,
        test_data: list[dict],
        ground_truths: list[GroundTruth],
        output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    ) -> dict[str, Path]:
        """Save vendor files, ground truth, system data, and seed SQL together."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        # Vendor Excel files
        for i, case_data in enumerate(test_data):
            vendor_df = pd.DataFrame(case_data["vendor"])
            vendor_df.to_excel(output / f"vendor_invoice_{i + 1:03d}.xlsx", index=False)

        # Ground truth JSON
        ground_truth_path = output / "ground_truth.json"
        ground_truth_path.write_text(
            json.dumps([gt.__dict__ for gt in ground_truths], indent=2), encoding="utf-8"
        )

        # System rows (flattened) + seed SQL from the SAME rows
        system_data: list[dict] = []
        for case_data in test_data:
            system_data.extend(case_data["system"])

        system_data_path = output / "system_data.json"
        system_data_path.write_text(json.dumps(system_data, indent=2), encoding="utf-8")

        seed_sql_path = output / "invoiceline_seed.sql"
        seed_sql_path.write_text(self.build_seed_sql(system_data), encoding="utf-8")

        print(f"Generated {len(test_data)} test cases in {output}")
        print("- Excel files: vendor_invoice_*.xlsx")
        print(f"- Ground truth: {ground_truth_path.name}")
        print(f"- System data: {system_data_path.name}")
        print(f"- Seed SQL: {seed_sql_path.name} (same source as ground truth)")

        return {
            "output_dir": output,
            "ground_truth": ground_truth_path,
            "system_data": system_data_path,
            "seed_sql": seed_sql_path,
        }


def generate_seed(
    num_cases_per_type: int = 5,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    random_seed: int | None = DEFAULT_RANDOM_SEED,
) -> dict[str, Path]:
    """Generate the full artifact set; entry point used by scripts/seed_db.py."""
    generator = SyntheticDataGenerator(random_seed=random_seed)
    test_data, ground_truths = generator.generate_test_suite(num_cases_per_type)
    return generator.save_test_data(test_data, ground_truths, output_dir)


if __name__ == "__main__":
    generate_seed()
