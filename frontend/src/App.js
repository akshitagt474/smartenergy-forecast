import React, { useState } from 'react';
import * as Icons from 'lucide-react';
import {
  LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer,
  AreaChart, Area, Legend
} from 'recharts';

// BUG FIX: use an env variable so the URL works outside localhost.
// Set REACT_APP_API_URL in your .env file for production deployments.
const API_BASE = process.env.REACT_APP_API_URL || 'http://127.0.0.1:8000';

// BUG FIX: format timestamps differently for 24h vs 7d views.
// Previously toLocaleTimeString() was always used, so all 168 points in the
// 7-day chart showed only "HH:MM" with no date — making the x-axis unreadable.
function formatTimestamp(isoString, rangeType) {
  const d = new Date(isoString);
  if (rangeType === '24h') {
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }
  // 7-day: show "Mon DD HH:MM" so each day is distinguishable
  return d.toLocaleDateString([], { weekday: 'short', month: 'numeric', day: 'numeric' })
    + ' ' + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function App() {
  const [file, setFile]             = useState(null);
  const [data, setData]             = useState(null);
  const [evaluation, setEvaluation] = useState([]);
  const [metrics, setMetrics]       = useState(null);
  const [rangeType, setRangeType]   = useState('24h');
  const [retrain, setRetrain]       = useState(false);
  const [loading, setLoading]       = useState(false);
  const [error, setError]           = useState(null);

  const handleForecast = async () => {
    if (!file) { setError('Please select a CSV file first.'); return; }

    setLoading(true);
    setError(null);
    setData(null);
    setEvaluation([]);
    setMetrics(null);

    const formData = new FormData();
    formData.append('file',       file);
    formData.append('range_type', rangeType);
    formData.append('retrain',    retrain);

    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || res.statusText);
      }

      const result = await res.json();

      // BUG FIX: pass rangeType to formatter so 7d view shows dates not just times
      const formatted = result.forecast.map((item) => ({
        time: formatTimestamp(item.timestamp, rangeType),
        kWh:  item.kWh,
      }));

      setEvaluation(result.evaluation || []);
      setData(formatted);
      setMetrics({ mae: result.mae, rmse: result.rmse });

    } catch (err) {
      setError(err.message || 'Something went wrong');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-6 md:p-12 font-sans">
      <div className="max-w-6xl mx-auto">

        {/* Header */}
        <header className="flex items-center justify-between mb-12">
          <div className="flex items-center gap-3">
            <div className="bg-emerald-500/20 p-2 rounded-lg">
              <Icons.Zap className="text-emerald-400 w-8 h-8" />
            </div>
            <h1 className="text-3xl font-bold tracking-tight">
              SmartEnergy <span className="text-emerald-400 font-mono">PRO</span>
            </h1>
          </div>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-4 gap-8">

          {/* Controls */}
          <div className="lg:col-span-1 space-y-6">
            <div className="bg-slate-900 border border-slate-800 p-6 rounded-2xl shadow-2xl">

              <h2 className="text-sm tracking-widest text-slate-500 mb-6 flex items-center gap-2 uppercase font-semibold">
                <Icons.Info size={14} /> Configuration
              </h2>

              <div className="space-y-5">

                {/* File upload — BUG FIX: show selected filename as feedback */}
                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-2 uppercase">
                    Upload Dataset (.csv)
                  </label>
                  <input
                    type="file"
                    accept=".csv"
                    onChange={(e) => setFile(e.target.files[0])}
                    className="block w-full text-xs text-slate-400 file:mr-3 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-xs file:font-semibold file:bg-emerald-500/10 file:text-emerald-400 hover:file:bg-emerald-500/20 cursor-pointer"
                  />
                  {file && (
                    <p className="mt-1.5 text-xs text-slate-500 truncate">
                      ✓ {file.name}
                    </p>
                  )}
                </div>

                {/* Forecast range */}
                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-2 uppercase">
                    Forecast Range
                  </label>
                  <select
                    value={rangeType}
                    onChange={(e) => setRangeType(e.target.value)}
                    className="w-full bg-slate-800 border border-slate-700 text-slate-200 text-sm rounded-lg px-3 py-2 focus:outline-none focus:ring-1 focus:ring-emerald-500"
                  >
                    <option value="24h">Next 24 Hours</option>
                    <option value="7d">Next 7 Days</option>
                  </select>
                </div>

                {/* Retrain toggle — BUG FIX: added ON/OFF label so state is obvious */}
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-slate-400 uppercase">
                    Retrain Model
                  </label>
                  <div className="flex items-center gap-2">
                    <span className={`text-xs font-mono ${retrain ? 'text-emerald-400' : 'text-slate-600'}`}>
                      {retrain ? 'ON' : 'OFF'}
                    </span>
                    <button
                      onClick={() => setRetrain(r => !r)}
                      className={`relative w-11 h-6 rounded-full transition-colors ${retrain ? 'bg-emerald-500' : 'bg-slate-700'}`}
                    >
                      <span className={`absolute top-0.5 left-0.5 w-5 h-5 bg-white rounded-full shadow transition-transform ${retrain ? 'translate-x-5' : 'translate-x-0'}`} />
                    </button>
                  </div>
                </div>

                <button
                  onClick={handleForecast}
                  disabled={loading}
                  className="w-full bg-emerald-500 hover:bg-emerald-600 disabled:bg-slate-800 disabled:text-slate-600 text-slate-950 font-bold py-3 rounded-xl transition-all flex items-center justify-center gap-2 shadow-lg shadow-emerald-500/10"
                >
                  {loading
                    ? <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-slate-950" />
                    : <Icons.Activity size={18} />
                  }
                  {loading ? 'Analyzing...' : 'Execute Forecast'}
                </button>

                {metrics && (
                  <div className="bg-emerald-500/10 border border-emerald-500/20 rounded-xl p-3 space-y-1 text-sm">
                    <div className="flex justify-between">
                      <span className="text-slate-400">MAE</span>
                      <span className="text-emerald-400 font-mono">{metrics.mae.toFixed(4)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">RMSE</span>
                      <span className="text-emerald-400 font-mono">{metrics.rmse.toFixed(4)}</span>
                    </div>
                  </div>
                )}

                {error && (
                  <div className="bg-red-500/10 border border-red-500/20 text-red-400 p-4 rounded-xl flex items-start gap-3 text-sm">
                    <Icons.AlertCircle size={18} className="shrink-0 mt-0.5" />
                    <p>{error}</p>
                  </div>
                )}

              </div>
            </div>
          </div>

          {/* Visualization */}
          <div className="lg:col-span-3 space-y-6">

            <div className="bg-slate-900 border border-slate-800 p-8 rounded-2xl shadow-2xl min-h-[300px] flex flex-col">
              <div className="mb-6">
                <h2 className="text-xl font-bold">Consumption Projection</h2>
                <p className="text-slate-500 text-sm">LSTM Neural Network Multi-step Inference</p>
              </div>

              {data ? (
                <div className="h-[280px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={data}>
                      <defs>
                        <linearGradient id="colorKwh" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%"  stopColor="#10b981" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#10b981" stopOpacity={0}   />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                      <XAxis
                        dataKey="time"
                        stroke="#475569"
                        fontSize={11}
                        interval="preserveStartEnd"
                        // 7d labels are longer — angle them to prevent overlap
                        angle={rangeType === '7d' ? -35 : 0}
                        textAnchor={rangeType === '7d' ? 'end' : 'middle'}
                        height={rangeType === '7d' ? 55 : 30}
                      />
                      <YAxis stroke="#475569" fontSize={12} unit=" kWh" />
                      <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #1e293b' }} />
                      <Area type="monotone" dataKey="kWh" stroke="#10b981" strokeWidth={3} fill="url(#colorKwh)" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex-grow flex flex-col items-center justify-center text-center">
                  <Icons.Upload size={48} className="text-slate-700 mx-auto mb-4" />
                  <p className="text-slate-500">Upload a CSV to begin forecasting</p>
                </div>
              )}
            </div>

            {evaluation.length > 0 && (
              <div className="bg-slate-900 border border-slate-800 p-8 rounded-2xl shadow-2xl">
                <div className="mb-6">
                  <h2 className="text-xl font-bold">Model Evaluation</h2>
                  <p className="text-slate-500 text-sm">Actual vs Predicted on held-out test data</p>
                </div>
                <div className="h-[280px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={evaluation}>
                      <CartesianGrid stroke="#1e293b" vertical={false} />
                      <XAxis dataKey="index" stroke="#475569" fontSize={11} />
                      <YAxis stroke="#475569" fontSize={12} unit=" kWh" />
                      <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #1e293b' }} />
                      <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
                      <Line type="monotone" dataKey="actual"    stroke="#f97316" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="predicted" stroke="#10b981" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

          </div>
        </div>
      </div>
    </div>
  );
}

export default App;