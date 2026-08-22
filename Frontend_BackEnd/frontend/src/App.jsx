import { useState } from "react";
import CRMTablePage from "./pages/CRMTablePage";
import CustomerDetail from "./pages/CustomerDetail";

/**
 * App root — manages which view is shown.
 * No router library needed: a single selectedCustomerId state drives
 * the CRM table ↔ customer detail toggle.
 */
export default function App() {
  const [selectedCustomerId, setSelectedCustomerId] = useState(null);

  return selectedCustomerId ? (
    <CustomerDetail
      customerId={selectedCustomerId}
      onBack={() => setSelectedCustomerId(null)}
    />
  ) : (
    <CRMTablePage onSelectCustomer={setSelectedCustomerId} />
  );
}
