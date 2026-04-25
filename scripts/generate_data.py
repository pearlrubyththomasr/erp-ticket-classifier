import json
import random
import logging
from pathlib import Path

# Import config from app
import sys
sys.path.append(str(Path(__file__).parent.parent))
from app.config import config, paths

logger = logging.getLogger(__name__)

# Expanded dataset with more realistic and varied examples
modules = {
    "FI": [
        "Invoice failed to post to general ledger",
        "Payment not matched to invoice",
        "Account reconciliation shows discrepancy",
        "Journal entry rejected due to invalid account",
        "Bank statement import failed",
        "Vendor payment stuck in approval workflow",
        "Tax calculation error on invoice",
        "Currency conversion rate missing",
        "Asset depreciation not calculated",
        "Budget exceeded for department",
        "Credit memo not applied correctly",
        "Cash flow report shows incorrect balance",
        "Intercompany transaction posting error",
        "Fixed asset acquisition not recorded",
        "Expense report approval timeout"
    ],
    "MM": [
        "Purchase order not created",
        "Vendor master data incomplete",
        "Material receipt quantity mismatch",
        "Purchase requisition approval stuck",
        "Supplier invoice blocked for payment",
        "Stock level not updated after goods receipt",
        "Material master price update failed",
        "Contract release strategy not working",
        "Goods issue to production order failed",
        "Source determination not finding vendor",
        "Purchase info record update error",
        "Material reservation not released",
        "Subcontracting process incomplete",
        "Service entry sheet not accepted",
        "Quality inspection lot creation failed"
    ],
    "SD": [
        "Sales order delivery date delay",
        "Customer credit limit exceeded",
        "Billing document not generated",
        "Shipping point determination error",
        "Pricing procedure not found",
        "Customer master data missing",
        "Delivery note printing failed",
        "Backorder processing issue",
        "Sales quotation expired",
        "Return order processing error",
        "Invoice cancellation not allowed",
        "Customer payment terms conflict",
        "Material availability check failed",
        "Sales block on customer master",
        "Tax determination error in sales"
    ],
    "HR": [
        "Payroll calculation error",
        "Leave request approval pending",
        "Employee master data update failed",
        "Time sheet submission rejected",
        "Benefits enrollment not processed",
        "Performance appraisal workflow stuck",
        "Training course booking error",
        "Recruitment requisition not approved",
        "Employee termination process incomplete",
        "Salary increase not reflected",
        "Attendance recording failed",
        "Overtime calculation incorrect",
        "Employee self-service portal down",
        "Succession planning data missing",
        "Compliance reporting error"
    ]
}


def generate_ticket_variations(base_text: str, num_variations: int = 3) -> list:
    """Generate semantic variations of a ticket description."""
    variations = [base_text]

    # Simple variations (could be enhanced with NLP)
    prefixes = ["Issue with", "Problem:", "Error:", "Urgent:", "Need help with"]
    suffixes = ["Please assist.", "This is blocking work.", "Requires immediate attention."]

    for _ in range(num_variations - 1):
        variation = base_text
        if random.random() > 0.5:
            variation = f"{random.choice(prefixes)} {variation}"
        if random.random() > 0.3:
            variation = f"{variation} {random.choice(suffixes)}"
        variations.append(variation)

    return variations


def generate():
    """Generate comprehensive training dataset."""
    dataset = []
    target_samples_per_module = 200  # Total 800 samples

    logger.info("Generating training dataset...")

    for module, examples in modules.items():
        samples_per_example = max(1, target_samples_per_module // len(examples))

        for example in examples:
            variations = generate_ticket_variations(example, samples_per_example)
            for variation in variations:
                dataset.append({
                    "text": variation,
                    "module": module
                })

    # Shuffle the dataset
    random.shuffle(dataset)

    # Ensure output directory exists
    paths["data_dir"].mkdir(parents=True, exist_ok=True)

    # Write to file
    try:
        with open(paths["tickets_data"], "w", encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        logger.info(f"Generated {len(dataset)} training samples and saved to {paths['tickets_data']}")
        print(f"✅ Generated {len(dataset)} training samples")
    except Exception as e:
        logger.error(f"Failed to write dataset: {e}")
        raise


if __name__ == "__main__":
    generate()