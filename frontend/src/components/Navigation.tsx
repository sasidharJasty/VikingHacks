import { NavLink } from 'react-router-dom';
import { Activity, Search, FileText, ShieldAlert } from 'lucide-react';

export default function Navigation() {
  return (
    <nav className="flex items-center justify-between bg-slate-900 border border-slate-800 p-4 mb-6 rounded-xl">
      <div className="flex items-center gap-3 text-slate-200">
        <ShieldAlert size={28} />
        <h1 className="text-2xl font-bold tracking-wider text-white">
          EVIDENCE <span className="text-slate-400">VAULT</span>
        </h1>
      </div>
      <div className="flex gap-3">
        <NavLink 
          to="/" 
          className={({ isActive }) => 
            `flex items-center gap-2 px-4 py-2 rounded-md transition-colors ${isActive ? 'bg-slate-100 text-slate-900 font-semibold' : 'text-slate-200 hover:bg-slate-800'}` 
          }
        >
          <Activity size={18} /> Dashboard
        </NavLink>
        <NavLink 
          to="/investigation" 
          className={({ isActive }) => 
            `flex items-center gap-2 px-4 py-2 rounded-md transition-colors ${isActive ? 'bg-slate-100 text-slate-900 font-semibold' : 'text-slate-200 hover:bg-slate-800'}` 
          }
        >
          <Search size={18} /> Investigation
        </NavLink>
        <NavLink 
          to="/reports" 
          className={({ isActive }) => 
            `flex items-center gap-2 px-4 py-2 rounded-md transition-colors ${isActive ? 'bg-slate-100 text-slate-900 font-semibold' : 'text-slate-200 hover:bg-slate-800'}` 
          }
        >
          <FileText size={18} /> Reporting
        </NavLink>
      </div>
    </nav>
  );
}