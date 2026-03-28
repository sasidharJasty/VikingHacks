import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';

import Navigation from './components/Navigation';
import AIAssistant from './components/AIAssistant';

import Dashboard from './pages/Dashboard';
import Investigation from './pages/Investigation';
import Reporting from './pages/Reporting';

function App() {
  return (
    <Router>
      <div className="min-h-screen text-slate-200 font-sans p-4 relative bg-slate-950">
        <Navigation />
        
        <main className="max-w-[1600px] mx-auto relative">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/investigation" element={<Investigation />} />
            <Route path="/reports" element={<Reporting />} />
          </Routes>
        </main>

        <AIAssistant />
      </div>
    </Router>
  );
}

export default App;
