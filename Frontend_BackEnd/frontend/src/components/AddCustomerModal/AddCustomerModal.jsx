import { useState } from "react";
import { UserPlus, User, CreditCard, Smartphone, Rocket, AlertTriangle, X } from "lucide-react";
import { createCustomer } from "../../api/client";
import LoadingSpinner from "../LoadingSpinner/LoadingSpinner";
import { useToast } from "../Toast/ToastContext";
import styles from "./AddCustomerModal.module.css";

export default function AddCustomerModal({ isOpen, onClose, onSuccess }) {
  const { addToast } = useToast();
  const [formData, setFormData] = useState({
    name: "",
    Gender: "Female",
    Age: 35,
    MaritalStatus: "Single",
    Dependents: 0,
    Occupation: "Salaried",
    IncomeGroup: "Lower-Mid",
    Education: "Bachelor",
    Region: "North",
    CityType: "Urban",
    ContractType: "Month-to-Month",
    PlanType: "Postpaid",
    InternetType: "Fiber",
    MonthlyCharges: 65.0,
    Tenure_Months: 1,
    PaymentMethod: "Credit Card",
    AutoPay: "No",
    VoicePlan: "Yes",
    SMSPlan: "Yes",
    OTTSubscription: "No",
    InternationalCalling: "No",
    FamilyPlan: "No",
    CustomerSatisfactionScore: 4.0,
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  if (!isOpen) return null;

  const handleChange = (e) => {
    const { name, value, type } = e.target;
    let parsedVal = value;
    if (type === "number") {
      parsedVal = value === "" ? "" : Number(value);
    }
    setFormData((prev) => ({ ...prev, [name]: parsedVal }));
    if (error) setError(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);

    // Validate all required fields
    const requiredFields = [
      "name", "Gender", "Age", "MaritalStatus", "Dependents",
      "Occupation", "IncomeGroup", "Education", "Region", "CityType",
      "ContractType", "PlanType", "InternetType", "MonthlyCharges",
      "Tenure_Months", "PaymentMethod", "AutoPay", "VoicePlan",
      "SMSPlan", "OTTSubscription", "InternationalCalling",
      "FamilyPlan", "CustomerSatisfactionScore"
    ];

    const missing = requiredFields.filter(
      field => !formData[field] && formData[field] !== 0 && formData[field] !== "No" && formData[field] !== "Yes"
    );
    
    if (missing.length > 0) {
      setError(`Missing required fields: ${missing.join(", ")}`);
      return;
    }

    if (!formData.name.trim()) {
      setError("Customer Full Name is required.");
      return;
    }

    setLoading(true);
    try {
      const context = await createCustomer(formData);
      const newId = context.prediction.customer_id;
      addToast(`Customer ${newId} (${formData.name}) added successfully!`, "success");
      onSuccess(newId);
    } catch (err) {
      setError(err.message || "Failed to create customer.");
      addToast(`Validation Error: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className={styles.overlay} onClick={onClose}>
      <div className={`${styles.modal} glass`} onClick={(e) => e.stopPropagation()}>
        <header className={styles.header}>
          <div className={styles.titleGroup}>
            <h2 className={styles.title}>
              <UserPlus size={20} className={styles.headerIcon} /> Add New Customer
            </h2>
            <p className={styles.subtitle}>
              Enter customer details to run real-time XGBoost churn risk, K-Means segmentation & SHAP analysis.
            </p>
          </div>
          <button className={styles.closeBtn} onClick={onClose} disabled={loading} aria-label="Close modal">
            <X size={20} />
          </button>
        </header>

        {error && (
          <div className={styles.errorBox}>
            <AlertTriangle size={16} /> <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className={styles.form}>
          <div className={styles.scrollArea}>
            {/* Section 1: Demographics & Personal Info */}
            <div className={styles.section}>
              <h3 className={styles.sectionTitle}>
                <User size={16} className={styles.sectionIcon} /> Demographics & Basic Info
              </h3>
              <div className={styles.grid}>
                <div className={styles.fieldFull}>
                  <label className={styles.label}>Full Name *</label>
                  <input
                    type="text"
                    name="name"
                    value={formData.name}
                    onChange={handleChange}
                    placeholder="e.g. Jane Doe"
                    className={styles.input}
                    required
                    disabled={loading}
                  />
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Gender</label>
                  <select name="Gender" value={formData.Gender} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Female">Female</option>
                    <option value="Male">Male</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Age (18-100)</label>
                  <input type="number" name="Age" min="18" max="100" value={formData.Age} onChange={handleChange} className={styles.input} required disabled={loading} />
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Marital Status</label>
                  <select name="MaritalStatus" value={formData.MaritalStatus} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Single">Single</option>
                    <option value="Married">Married</option>
                    <option value="Divorced">Divorced</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Dependents</label>
                  <input type="number" name="Dependents" min="0" value={formData.Dependents} onChange={handleChange} className={styles.input} required disabled={loading} />
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Occupation</label>
                  <select name="Occupation" value={formData.Occupation} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Salaried">Salaried</option>
                    <option value="Self-Employed">Self-Employed</option>
                    <option value="Student">Student</option>
                    <option value="Retired">Retired</option>
                    <option value="Unemployed">Unemployed</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Income Group</label>
                  <select name="IncomeGroup" value={formData.IncomeGroup} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Low">Low</option>
                    <option value="Lower-Mid">Lower-Mid</option>
                    <option value="Upper-Mid">Upper-Mid</option>
                    <option value="High">High</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Education</label>
                  <select name="Education" value={formData.Education} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="High School">High School</option>
                    <option value="Diploma">Diploma</option>
                    <option value="Bachelor">Bachelor</option>
                    <option value="Master">Master</option>
                    <option value="PhD">PhD</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Region</label>
                  <select name="Region" value={formData.Region} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="North">North</option>
                    <option value="South">South</option>
                    <option value="East">East</option>
                    <option value="West">West</option>
                    <option value="Central">Central</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>City Type</label>
                  <select name="CityType" value={formData.CityType} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Urban">Urban</option>
                    <option value="Suburban">Suburban</option>
                    <option value="Rural">Rural</option>
                  </select>
                </div>
              </div>
            </div>

            {/* Section 2: Contract & Billing Info */}
            <div className={styles.section}>
              <h3 className={styles.sectionTitle}>
                <CreditCard size={16} className={styles.sectionIcon} /> Contract & Billing Details
              </h3>
              <div className={styles.grid}>
                <div className={styles.field}>
                  <label className={styles.label}>Contract Term</label>
                  <select name="ContractType" value={formData.ContractType} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Month-to-Month">Month-to-Month</option>
                    <option value="One Year">One Year</option>
                    <option value="Two Year">Two Year</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Plan Type</label>
                  <select name="PlanType" value={formData.PlanType} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Postpaid">Postpaid</option>
                    <option value="Prepaid">Prepaid</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Internet Service</label>
                  <select name="InternetType" value={formData.InternetType} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Fiber">Fiber</option>
                    <option value="5G">5G</option>
                    <option value="DSL">DSL</option>
                    <option value="None">None</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Monthly Bill ($)</label>
                  <input type="number" step="0.01" min="0" name="MonthlyCharges" value={formData.MonthlyCharges} onChange={handleChange} className={styles.input} required disabled={loading} />
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Tenure (Months)</label>
                  <input type="number" min="1" name="Tenure_Months" value={formData.Tenure_Months} onChange={handleChange} className={styles.input} required disabled={loading} />
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Payment Method</label>
                  <select name="PaymentMethod" value={formData.PaymentMethod} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Credit Card">Credit Card</option>
                    <option value="Bank Transfer">Bank Transfer</option>
                    <option value="UPI">UPI</option>
                    <option value="Cash">Cash</option>
                    <option value="Debit Card">Debit Card</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>AutoPay Enrolled</label>
                  <select name="AutoPay" value={formData.AutoPay} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>
              </div>
            </div>

            {/* Section 3: Add-on Services & Initial Satisfaction */}
            <div className={styles.section}>
              <h3 className={styles.sectionTitle}>
                <Smartphone size={16} className={styles.sectionIcon} /> Plans, Addons & Initial CSAT
              </h3>
              <div className={styles.grid}>
                <div className={styles.field}>
                  <label className={styles.label}>Voice Plan</label>
                  <select name="VoicePlan" value={formData.VoicePlan} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Yes">Yes</option>
                    <option value="No">No</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>SMS Plan</label>
                  <select name="SMSPlan" value={formData.SMSPlan} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="Yes">Yes</option>
                    <option value="No">No</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>OTT Subscription</label>
                  <select name="OTTSubscription" value={formData.OTTSubscription} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>International Calling</label>
                  <select name="InternationalCalling" value={formData.InternationalCalling} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Family Plan</label>
                  <select name="FamilyPlan" value={formData.FamilyPlan} onChange={handleChange} className={styles.select} disabled={loading}>
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div className={styles.field}>
                  <label className={styles.label}>Initial CSAT Rating (1-5)</label>
                  <input type="number" step="0.1" min="1.0" max="5.0" name="CustomerSatisfactionScore" value={formData.CustomerSatisfactionScore} onChange={handleChange} className={styles.input} required disabled={loading} />
                </div>
              </div>
            </div>
          </div>

          {/* Footer Actions */}
          <footer className={styles.footer}>
            <button type="button" className={styles.cancelBtn} onClick={onClose} disabled={loading}>
              Cancel
            </button>
            <button type="submit" className={styles.submitBtn} disabled={loading}>
              {loading ? (
                <LoadingSpinner size="sm" label="Running Prediction Pipeline..." />
              ) : (
                <>
                  <Rocket size={16} /> <span>Save & Run Prediction</span>
                </>
              )}
            </button>
          </footer>
        </form>
      </div>
    </div>
  );
}
