import { useState } from 'react';
import { Bot, X, MessageSquare } from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export default function AIAssistant() {
  const [isOpen, setIsOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState<{role: 'user' | 'ai', content: string}[]>([
    { role: 'ai', content: 'Hello. I summarize live system data (timeline events, tracked IDs, evidence counts, and stream status).' }
  ]);

  const handleSend = () => {
    if (!query) return;
    
    // Add user question
    setMessages(prev => [...prev, { role: 'user', content: query }]);
    const currentQuery = query;
    setQuery('');

    fetch(`${API_BASE}/api/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ query: currentQuery }),
    })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error('Assistant API failed');
        }
        return response.json();
      })
      .then((data) => {
        const context = data.context
          ? `\n\nContext: events=${(data.context.recentEvents || []).length}, gallery=${data.context.galleryCount}, evidence=${data.context.evidenceCount}`
          : '';
        setMessages((prev) => [
          ...prev,
          {
            role: 'ai',
            content: `${data.answer}${context}`,
          },
        ]);
      })
      .catch((error) => {
        setMessages((prev) => [
          ...prev,
          {
            role: 'ai',
            content: `Assistant error: ${error instanceof Error ? error.message : 'Unknown error'}`,
          },
        ]);
      });
  };

  if (!isOpen) {
    return (
      <button 
        onClick={() => setIsOpen(true)}
        className="fixed bottom-6 right-6 bg-blue-600 hover:bg-blue-500 text-white p-4 rounded-full shadow-2xl flex items-center justify-center z-50 transition-transform hover:scale-105"
      >
        <MessageSquare size={24} />
      </button>
    );
  }

  return (
    <div className="fixed bottom-6 right-6 w-96 h-[500px] bg-slate-900 border border-slate-700 rounded-xl shadow-2xl flex flex-col z-50 overflow-hidden">
      <div className="bg-slate-800 p-4 border-b border-slate-700 flex justify-between items-center text-white">
        <div className="flex items-center gap-2 font-semibold">
          <Bot size={20} className="text-cyan-300" /> AI Assistant
        </div>
        <button onClick={() => setIsOpen(false)} className="text-slate-400 hover:text-white">
          <X size={20} />
        </button>
      </div>
      
      <div className="flex-1 p-4 overflow-y-auto space-y-4 custom-scrollbar bg-slate-950">
        {messages.map((msg, i) => (
          <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div className={`max-w-[85%] px-4 py-2 rounded-lg text-sm whitespace-pre-wrap ${msg.role === 'user' ? 'bg-blue-600 text-white rounded-tr-none' : 'bg-slate-800 text-slate-200 rounded-tl-none border border-slate-700'}`}>
              {msg.content}
            </div>
          </div>
        ))}
      </div>

      <div className="p-3 bg-slate-800 border-t border-slate-700 flex gap-2">
        <input 
          type="text" 
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && handleSend()}
          placeholder="Query metadata..." 
          className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
        />
        <button 
          onClick={handleSend}
          className="bg-blue-600 hover:bg-blue-500 p-2 rounded-lg text-white"
        >
          <Bot size={18} />
        </button>
      </div>
    </div>
  );
}