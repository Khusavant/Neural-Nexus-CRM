import { useState } from "react";
import CRMTablePage from "./pages/CRMTablePage";
import CustomersDirectoryPage from "./pages/CustomersDirectoryPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import CustomerDetail from "./pages/CustomerDetail";

/**
 * App root — manages tab navigation (Dashboard / Customers / Analytics)
 * and selected customer detail view.
 */
export default function App() {
  const [selectedCustomerId, setSelectedCustomerId] = useState(null);
  const [activeTab, setActiveTab] = useState("dashboard");

  const handleNavigate = (tab) => {
    setSelectedCustomerId(null);
    setActiveTab(tab);
  };

  const renderCurrentView = () => {
    if (selectedCustomerId) {
      return (
        <CustomerDetail
          customerId={selectedCustomerId}
          onBack={() => setSelectedCustomerId(null)}
        />
      );
    }

    if (activeTab === "customers") {
      return (
        <CustomersDirectoryPage
          onSelectCustomer={setSelectedCustomerId}
          onNavigate={handleNavigate}
        />
      );
    }

    if (activeTab === "analytics") {
      return <AnalyticsPage onNavigate={handleNavigate} />;
    }

    return (
      <CRMTablePage
        onSelectCustomer={setSelectedCustomerId}
        onNavigate={handleNavigate}
      />
    );
  };

  return (
    <div key={selectedCustomerId ? `detail-${selectedCustomerId}` : activeTab} className="viewContainer">
      {renderCurrentView()}
    </div>
  );
}


