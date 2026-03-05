"use client";

import { useState, useEffect, useCallback } from "react";
import {
  Zap,
  BarChart3,
  Activity,
  Brain,
  ArrowRight,
  CheckCircle,
  AlertTriangle,
  Loader2,
  Info,
  TrendingUp,
  Database,
  Gauge,
  Clock,
  Wind,
} from "lucide-react";
import {
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
} from "recharts";

// ---------- Types ----------
interface PredictionResult {
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  input_features_used: number;
}

interface ModelInfo {
  model_name: string;
  classes: string[];
  num_features: number;
  test_metrics: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
  };
  model_loaded: boolean;
}

interface DatasetStats {
  total_samples: number;
  num_features: number;
  load_type_distribution: Record<string, number>;
  date_range: { start: string; end: string };
  features: string[];
}

// ---------- Constants ----------
const LOAD_COLORS: Record<string, string> = {
  Light_Load: "#22c55e",
  Medium_Load: "#f59e0b",
  Maximum_Load: "#ef4444",
};

const LOAD_ICONS: Record<string, React.ReactNode> = {
  Light_Load: <Wind className="w-6 h-6" />,
  Medium_Load: <Activity className="w-6 h-6" />,
  Maximum_Load: <Zap className="w-6 h-6" />,
};

const API = "/api";

// ---------- Components ----------

function StatCard({
  label,
  value,
  icon,
  color = "indigo",
}: {
  label: string;
  value: string;
  icon: React.ReactNode;
  color?: string;
}) {
  const colorMap: Record<string, string> = {
    indigo: "from-indigo-500/10 to-indigo-500/5 border-indigo-500/20",
    green: "from-green-500/10 to-green-500/5 border-green-500/20",
    amber: "from-amber-500/10 to-amber-500/5 border-amber-500/20",
    rose: "from-rose-500/10 to-rose-500/5 border-rose-500/20",
  };

  return (
    <div
      className={`bg-gradient-to-br ${colorMap[color]} border rounded-2xl p-5 flex items-center gap-4 transition-all duration-300 hover:scale-[1.02]`}
    >
      <div className="text-white/60">{icon}</div>
      <div>
        <p className="text-xs uppercase tracking-wider text-white/40 font-medium">
          {label}
        </p>
        <p className="text-xl font-bold text-white/90 mt-0.5">{value}</p>
      </div>
    </div>
  );
}

function InputField({
  label,
  name,
  value,
  onChange,
  min,
  max,
  step,
  unit,
  icon,
}: {
  label: string;
  name: string;
  value: number;
  onChange: (name: string, value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  unit?: string;
  icon: React.ReactNode;
}) {
  return (
    <div className="group">
      <label className="flex items-center gap-2 text-xs font-medium text-white/50 uppercase tracking-wider mb-2">
        <span className="text-white/30">{icon}</span>
        {label}
      </label>
      <div className="relative">
        <input
          type="number"
          name={name}
          value={value}
          onChange={(e) => onChange(name, parseFloat(e.target.value) || 0)}
          min={min}
          max={max}
          step={step || 0.01}
          className="w-full bg-white/[0.04] border border-white/[0.08] rounded-xl px-4 py-3 text-white placeholder-white/20 focus:outline-none focus:border-indigo-500/50 focus:bg-white/[0.06] transition-all duration-200 text-sm font-medium"
        />
        {unit && (
          <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-white/30 font-medium">
            {unit}
          </span>
        )}
      </div>
    </div>
  );
}

function LoadTypeIndicator({ type, confidence }: { type: string; confidence: number }) {
  const color = LOAD_COLORS[type] || "#6366f1";
  const icon = LOAD_ICONS[type] || <Zap className="w-6 h-6" />;
  const displayName = type.replace("_", " ");

  return (
    <div className="flex flex-col items-center gap-4 py-4 animate-fade-in">
      <div
        className="w-20 h-20 rounded-full flex items-center justify-center glow-indigo"
        style={{ backgroundColor: `${color}20`, boxShadow: `0 0 30px ${color}30` }}
      >
        <div style={{ color }}>{icon}</div>
      </div>
      <div className="text-center">
        <p className="text-2xl font-bold" style={{ color }}>
          {displayName}
        </p>
        <p className="text-white/40 text-sm mt-1">
          Confidence: <span className="text-white/70 font-semibold">{(confidence * 100).toFixed(1)}%</span>
        </p>
      </div>
    </div>
  );
}

// ---------- Main Page ----------
export default function Home() {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [datasetStats, setDatasetStats] = useState<DatasetStats | null>(null);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"predict" | "dashboard" | "about">("predict");

  const [formData, setFormData] = useState({
    Usage_kWh: 3.5,
    Lagging_Current_Reactive_Power_kVarh: 4.0,
    Leading_Current_Reactive_Power_kVarh: 0.0,
    CO2_tCO2: 0.0,
    Lagging_Current_Power_Factor: 65.0,
    Leading_Current_Power_Factor: 100.0,
    NSM: 43200,
    date_time: "01-06-2018 12:00",
  });

  // Fetch model info & dataset stats on mount
  useEffect(() => {
    fetch(`${API}/model-info`)
      .then((r) => r.json())
      .then(setModelInfo)
      .catch(() => {});

    fetch(`${API}/dataset-stats`)
      .then((r) => r.json())
      .then(setDatasetStats)
      .catch(() => {});
  }, []);

  const handleInputChange = useCallback((name: string, value: number) => {
    setFormData((prev) => ({ ...prev, [name]: value }));
  }, []);

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      const res = await fetch(`${API}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(formData),
      });

      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.detail || "Prediction failed");
      }

      const data: PredictionResult = await res.json();
      setPrediction(data);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "An unexpected error occurred");
    } finally {
      setLoading(false);
    }
  };

  const probData = prediction
    ? Object.entries(prediction.probabilities).map(([name, value]) => ({
        name: name.replace("_", " "),
        value: parseFloat((value * 100).toFixed(1)),
        fill: LOAD_COLORS[name] || "#6366f1",
      }))
    : [];

  const metricsData = modelInfo
    ? [
        { metric: "Accuracy", value: parseFloat((modelInfo.test_metrics.accuracy * 100).toFixed(1)), fullMark: 100 },
        { metric: "Precision", value: parseFloat((modelInfo.test_metrics.precision * 100).toFixed(1)), fullMark: 100 },
        { metric: "Recall", value: parseFloat((modelInfo.test_metrics.recall * 100).toFixed(1)), fullMark: 100 },
        { metric: "F1 Score", value: parseFloat((modelInfo.test_metrics.f1_score * 100).toFixed(1)), fullMark: 100 },
      ]
    : [];

  const distData = datasetStats
    ? Object.entries(datasetStats.load_type_distribution).map(([name, count]) => ({
        name: name.replace("_", " "),
        count,
        fill: LOAD_COLORS[name] || "#6366f1",
      }))
    : [];

  return (
    <div className="min-h-screen pb-16">
      {/* Header */}
      <header className="border-b border-white/[0.06] bg-[#0a0a0f]/80 backdrop-blur-xl sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center">
              <Zap className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-white tracking-tight">LoadPredict</h1>
              <p className="text-[10px] text-white/30 uppercase tracking-widest font-medium">
                Power System Intelligence
              </p>
            </div>
          </div>

          {/* Nav Tabs */}
          <nav className="flex items-center gap-1 bg-white/[0.04] rounded-xl p-1">
            {(["predict", "dashboard", "about"] as const).map((tab) => (
              <button
                key={tab}
                onClick={() => setActiveTab(tab)}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition-all duration-200 ${
                  activeTab === tab
                    ? "bg-indigo-500/20 text-indigo-300"
                    : "text-white/40 hover:text-white/60"
                }`}
              >
                {tab.charAt(0).toUpperCase() + tab.slice(1)}
              </button>
            ))}
          </nav>

          {/* Status */}
          <div className="flex items-center gap-2">
            <div
              className={`w-2 h-2 rounded-full ${modelInfo?.model_loaded ? "bg-green-400 animate-pulse-slow" : "bg-red-400"}`}
            />
            <span className="text-xs text-white/40">
              {modelInfo?.model_loaded ? "Model Online" : "Model Offline"}
            </span>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 mt-8">
        {/* ==================== PREDICT TAB ==================== */}
        {activeTab === "predict" && (
          <div className="animate-fade-in">
            {/* Hero */}
            <div className="text-center mb-10">
              <h2 className="text-4xl font-extrabold gradient-text mb-3">
                Load Type Prediction
              </h2>
              <p className="text-white/40 max-w-xl mx-auto text-sm leading-relaxed">
                Enter power system parameters to predict the load classification using our
                trained machine learning model.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-5 gap-8">
              {/* Input Form */}
              <div className="lg:col-span-3 glass-card p-8">
                <div className="flex items-center gap-3 mb-6">
                  <div className="w-8 h-8 rounded-lg bg-indigo-500/10 flex items-center justify-center">
                    <Gauge className="w-4 h-4 text-indigo-400" />
                  </div>
                  <h3 className="text-lg font-semibold text-white/80">System Parameters</h3>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
                  <InputField
                    label="Usage"
                    name="Usage_kWh"
                    value={formData.Usage_kWh}
                    onChange={handleInputChange}
                    min={0}
                    unit="kWh"
                    icon={<Zap className="w-3.5 h-3.5" />}
                  />
                  <InputField
                    label="Lagging Reactive Power"
                    name="Lagging_Current_Reactive_Power_kVarh"
                    value={formData.Lagging_Current_Reactive_Power_kVarh}
                    onChange={handleInputChange}
                    min={0}
                    unit="kVarh"
                    icon={<Activity className="w-3.5 h-3.5" />}
                  />
                  <InputField
                    label="Leading Reactive Power"
                    name="Leading_Current_Reactive_Power_kVarh"
                    value={formData.Leading_Current_Reactive_Power_kVarh}
                    onChange={handleInputChange}
                    min={0}
                    unit="kVarh"
                    icon={<Activity className="w-3.5 h-3.5" />}
                  />
                  <InputField
                    label="CO₂ Emissions"
                    name="CO2_tCO2"
                    value={formData.CO2_tCO2}
                    onChange={handleInputChange}
                    min={0}
                    unit="tCO₂"
                    icon={<Wind className="w-3.5 h-3.5" />}
                  />
                  <InputField
                    label="Lagging Power Factor"
                    name="Lagging_Current_Power_Factor"
                    value={formData.Lagging_Current_Power_Factor}
                    onChange={handleInputChange}
                    min={0}
                    max={100}
                    unit="%"
                    icon={<TrendingUp className="w-3.5 h-3.5" />}
                  />
                  <InputField
                    label="Leading Power Factor"
                    name="Leading_Current_Power_Factor"
                    value={formData.Leading_Current_Power_Factor}
                    onChange={handleInputChange}
                    min={0}
                    max={100}
                    unit="%"
                    icon={<TrendingUp className="w-3.5 h-3.5" />}
                  />
                  <InputField
                    label="Seconds from Midnight"
                    name="NSM"
                    value={formData.NSM}
                    onChange={handleInputChange}
                    min={0}
                    max={86400}
                    step={900}
                    unit="s"
                    icon={<Clock className="w-3.5 h-3.5" />}
                  />
                  <div className="group">
                    <label className="flex items-center gap-2 text-xs font-medium text-white/50 uppercase tracking-wider mb-2">
                      <span className="text-white/30">
                        <Clock className="w-3.5 h-3.5" />
                      </span>
                      Date & Time
                    </label>
                    <input
                      type="text"
                      value={formData.date_time}
                      onChange={(e) =>
                        setFormData((p) => ({ ...p, date_time: e.target.value }))
                      }
                      placeholder="DD-MM-YYYY HH:MM"
                      className="w-full bg-white/[0.04] border border-white/[0.08] rounded-xl px-4 py-3 text-white placeholder-white/20 focus:outline-none focus:border-indigo-500/50 focus:bg-white/[0.06] transition-all duration-200 text-sm font-medium"
                    />
                  </div>
                </div>

                <button
                  onClick={handlePredict}
                  disabled={loading}
                  className="mt-8 w-full bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-500 hover:to-purple-500 text-white font-semibold py-3.5 rounded-xl flex items-center justify-center gap-2 transition-all duration-300 disabled:opacity-50 disabled:cursor-not-allowed hover:shadow-lg hover:shadow-indigo-500/20 active:scale-[0.99]"
                >
                  {loading ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Analyzing...
                    </>
                  ) : (
                    <>
                      <Brain className="w-4 h-4" />
                      Predict Load Type
                      <ArrowRight className="w-4 h-4" />
                    </>
                  )}
                </button>
              </div>

              {/* Result Panel */}
              <div className="lg:col-span-2 glass-card p-8 flex flex-col">
                <div className="flex items-center gap-3 mb-6">
                  <div className="w-8 h-8 rounded-lg bg-purple-500/10 flex items-center justify-center">
                    <BarChart3 className="w-4 h-4 text-purple-400" />
                  </div>
                  <h3 className="text-lg font-semibold text-white/80">Prediction Result</h3>
                </div>

                {!prediction && !error && !loading && (
                  <div className="flex-1 flex flex-col items-center justify-center text-center text-white/20">
                    <Brain className="w-16 h-16 mb-4 opacity-20" />
                    <p className="text-sm">Enter parameters and click predict to see results</p>
                  </div>
                )}

                {error && (
                  <div className="bg-red-500/10 border border-red-500/20 rounded-xl p-4 flex items-start gap-3 animate-fade-in">
                    <AlertTriangle className="w-5 h-5 text-red-400 flex-shrink-0 mt-0.5" />
                    <div>
                      <p className="text-red-300 text-sm font-medium">Prediction Error</p>
                      <p className="text-red-300/60 text-xs mt-1">{error}</p>
                    </div>
                  </div>
                )}

                {prediction && (
                  <div className="flex-1 flex flex-col gap-6 animate-slide-up">
                    <LoadTypeIndicator
                      type={prediction.predicted_class}
                      confidence={prediction.confidence}
                    />

                    {/* Probability Bars */}
                    <div className="space-y-3">
                      <p className="text-xs text-white/40 uppercase tracking-wider font-medium">
                        Class Probabilities
                      </p>
                      {Object.entries(prediction.probabilities).map(([cls, prob]) => (
                        <div key={cls}>
                          <div className="flex justify-between text-xs mb-1">
                            <span className="text-white/60">{cls.replace("_", " ")}</span>
                            <span className="text-white/80 font-semibold">
                              {(prob * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-2 bg-white/[0.04] rounded-full overflow-hidden">
                            <div
                              className="h-full rounded-full transition-all duration-700 ease-out"
                              style={{
                                width: `${prob * 100}%`,
                                backgroundColor: LOAD_COLORS[cls] || "#6366f1",
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Pie Chart */}
                    <div className="mt-2">
                      <ResponsiveContainer width="100%" height={180}>
                        <PieChart>
                          <Pie
                            data={probData}
                            cx="50%"
                            cy="50%"
                            innerRadius={45}
                            outerRadius={75}
                            paddingAngle={3}
                            dataKey="value"
                            stroke="none"
                          >
                            {probData.map((entry, i) => (
                              <Cell key={i} fill={entry.fill} />
                            ))}
                          </Pie>
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#1a1a2e",
                              border: "1px solid rgba(255,255,255,0.1)",
                              borderRadius: "12px",
                              fontSize: "12px",
                            }}
                            formatter={(value: number) => [`${value}%`, "Probability"]}
                          />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>

                    <div className="flex items-center gap-2 text-xs text-white/30 mt-auto">
                      <CheckCircle className="w-3.5 h-3.5 text-green-400" />
                      <span>{prediction.input_features_used} features used</span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ==================== DASHBOARD TAB ==================== */}
        {activeTab === "dashboard" && (
          <div className="animate-fade-in">
            <div className="text-center mb-10">
              <h2 className="text-4xl font-extrabold gradient-text mb-3">
                Model Dashboard
              </h2>
              <p className="text-white/40 max-w-xl mx-auto text-sm leading-relaxed">
                Performance metrics, dataset overview, and model analytics.
              </p>
            </div>

            {/* Stats Row */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
              <StatCard
                label="Total Samples"
                value={datasetStats ? datasetStats.total_samples.toLocaleString() : "—"}
                icon={<Database className="w-5 h-5" />}
                color="indigo"
              />
              <StatCard
                label="Features"
                value={modelInfo ? modelInfo.num_features.toString() : "—"}
                icon={<BarChart3 className="w-5 h-5" />}
                color="green"
              />
              <StatCard
                label="Model"
                value={modelInfo ? modelInfo.model_name.split(" ")[0] : "—"}
                icon={<Brain className="w-5 h-5" />}
                color="amber"
              />
              <StatCard
                label="F1 Score"
                value={
                  modelInfo
                    ? `${(modelInfo.test_metrics.f1_score * 100).toFixed(1)}%`
                    : "—"
                }
                icon={<TrendingUp className="w-5 h-5" />}
                color="rose"
              />
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              {/* Model Performance Radar */}
              <div className="glass-card p-8">
                <div className="flex items-center gap-3 mb-6">
                  <div className="w-8 h-8 rounded-lg bg-indigo-500/10 flex items-center justify-center">
                    <Activity className="w-4 h-4 text-indigo-400" />
                  </div>
                  <h3 className="text-lg font-semibold text-white/80">Model Performance</h3>
                </div>

                {metricsData.length > 0 ? (
                  <>
                    <ResponsiveContainer width="100%" height={300}>
                      <RadarChart data={metricsData}>
                        <PolarGrid stroke="rgba(255,255,255,0.06)" />
                        <PolarAngleAxis
                          dataKey="metric"
                          tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 12 }}
                        />
                        <PolarRadiusAxis
                          angle={30}
                          domain={[0, 100]}
                          tick={{ fill: "rgba(255,255,255,0.3)", fontSize: 10 }}
                        />
                        <Radar
                          name="Score"
                          dataKey="value"
                          stroke="#6366f1"
                          fill="#6366f1"
                          fillOpacity={0.2}
                          strokeWidth={2}
                        />
                      </RadarChart>
                    </ResponsiveContainer>

                    <div className="grid grid-cols-2 gap-3 mt-4">
                      {metricsData.map((m) => (
                        <div
                          key={m.metric}
                          className="bg-white/[0.03] rounded-xl p-3 text-center"
                        >
                          <p className="text-xs text-white/40">{m.metric}</p>
                          <p className="text-lg font-bold text-white/80 mt-0.5">
                            {m.value}%
                          </p>
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div className="h-[300px] flex items-center justify-center text-white/20 text-sm">
                    <Loader2 className="w-5 h-5 animate-spin mr-2" /> Loading metrics...
                  </div>
                )}
              </div>

              {/* Dataset Distribution */}
              <div className="glass-card p-8">
                <div className="flex items-center gap-3 mb-6">
                  <div className="w-8 h-8 rounded-lg bg-purple-500/10 flex items-center justify-center">
                    <Database className="w-4 h-4 text-purple-400" />
                  </div>
                  <h3 className="text-lg font-semibold text-white/80">Load Distribution</h3>
                </div>

                {distData.length > 0 ? (
                  <>
                    <ResponsiveContainer width="100%" height={300}>
                      <BarChart data={distData} barSize={60}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                        <XAxis
                          dataKey="name"
                          tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                          axisLine={{ stroke: "rgba(255,255,255,0.1)" }}
                        />
                        <YAxis
                          tick={{ fill: "rgba(255,255,255,0.3)", fontSize: 10 }}
                          axisLine={{ stroke: "rgba(255,255,255,0.1)" }}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#1a1a2e",
                            border: "1px solid rgba(255,255,255,0.1)",
                            borderRadius: "12px",
                            fontSize: "12px",
                          }}
                          formatter={(value: number) => [value.toLocaleString(), "Samples"]}
                        />
                        <Bar dataKey="count" radius={[8, 8, 0, 0]}>
                          {distData.map((entry, i) => (
                            <Cell key={i} fill={entry.fill} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>

                    <div className="grid grid-cols-3 gap-3 mt-4">
                      {distData.map((d) => (
                        <div
                          key={d.name}
                          className="bg-white/[0.03] rounded-xl p-3 text-center"
                        >
                          <div
                            className="w-3 h-3 rounded-full mx-auto mb-1"
                            style={{ backgroundColor: d.fill }}
                          />
                          <p className="text-[10px] text-white/40">{d.name}</p>
                          <p className="text-sm font-bold text-white/80">
                            {d.count.toLocaleString()}
                          </p>
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div className="h-[300px] flex items-center justify-center text-white/20 text-sm">
                    <Loader2 className="w-5 h-5 animate-spin mr-2" /> Loading data...
                  </div>
                )}
              </div>
            </div>

            {/* Date Range Info */}
            {datasetStats && (
              <div className="glass-card p-6 mt-8">
                <div className="flex items-center gap-3 mb-4">
                  <Info className="w-4 h-4 text-white/40" />
                  <h3 className="text-sm font-semibold text-white/60">Dataset Information</h3>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
                  <div>
                    <p className="text-white/40 text-xs">Date Range</p>
                    <p className="text-white/70 font-medium mt-1">
                      {new Date(datasetStats.date_range.start).toLocaleDateString()} —{" "}
                      {new Date(datasetStats.date_range.end).toLocaleDateString()}
                    </p>
                  </div>
                  <div>
                    <p className="text-white/40 text-xs">Raw Features</p>
                    <p className="text-white/70 font-medium mt-1">
                      {datasetStats.features.join(", ")}
                    </p>
                  </div>
                  <div>
                    <p className="text-white/40 text-xs">Validation Strategy</p>
                    <p className="text-white/70 font-medium mt-1">
                      Last month (Dec 2018) held out as test set
                    </p>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ==================== ABOUT TAB ==================== */}
        {activeTab === "about" && (
          <div className="animate-fade-in max-w-3xl mx-auto">
            <div className="text-center mb-10">
              <h2 className="text-4xl font-extrabold gradient-text mb-3">About</h2>
              <p className="text-white/40 max-w-xl mx-auto text-sm leading-relaxed">
                Technical details of the prediction system.
              </p>
            </div>

            <div className="space-y-6">
              <div className="glass-card p-8">
                <h3 className="text-lg font-semibold text-white/80 mb-4 flex items-center gap-2">
                  <Brain className="w-5 h-5 text-indigo-400" /> Project Overview
                </h3>
                <p className="text-white/50 text-sm leading-relaxed">
                  This application predicts the load type of a power system — categorized as
                  <span className="text-green-400 font-medium"> Light Load</span>,
                  <span className="text-amber-400 font-medium"> Medium Load</span>, or
                  <span className="text-red-400 font-medium"> Maximum Load</span> — based on
                  energy consumption and power factor measurements. The model was trained on
                  a full year of 15-minute interval data from 2018.
                </p>
              </div>

              <div className="glass-card p-8">
                <h3 className="text-lg font-semibold text-white/80 mb-4 flex items-center gap-2">
                  <BarChart3 className="w-5 h-5 text-purple-400" /> Methodology
                </h3>
                <div className="space-y-3 text-sm text-white/50 leading-relaxed">
                  <div className="flex items-start gap-3">
                    <span className="text-indigo-400 font-bold text-xs mt-1">01</span>
                    <p>
                      <span className="text-white/70 font-medium">Data Preprocessing:</span>{" "}
                      Outlier capping (IQR), median imputation for missing values, datetime parsing.
                    </p>
                  </div>
                  <div className="flex items-start gap-3">
                    <span className="text-indigo-400 font-bold text-xs mt-1">02</span>
                    <p>
                      <span className="text-white/70 font-medium">Feature Engineering:</span>{" "}
                      Temporal features (hour, day, month), cyclical encoding, interaction features,
                      power factor ratios.
                    </p>
                  </div>
                  <div className="flex items-start gap-3">
                    <span className="text-indigo-400 font-bold text-xs mt-1">03</span>
                    <p>
                      <span className="text-white/70 font-medium">Model Selection:</span>{" "}
                      Compared 7 classifiers (LR, KNN, RF, ET, GBM, XGBoost, LightGBM) with
                      5-fold stratified CV, then tuned top 3 with RandomizedSearchCV.
                    </p>
                  </div>
                  <div className="flex items-start gap-3">
                    <span className="text-indigo-400 font-bold text-xs mt-1">04</span>
                    <p>
                      <span className="text-white/70 font-medium">Ensemble:</span> Soft-voting
                      ensemble of tuned LightGBM, XGBoost, and Random Forest.
                    </p>
                  </div>
                  <div className="flex items-start gap-3">
                    <span className="text-indigo-400 font-bold text-xs mt-1">05</span>
                    <p>
                      <span className="text-white/70 font-medium">Validation:</span> December
                      2018 held out as temporal test set for realistic evaluation.
                    </p>
                  </div>
                </div>
              </div>

              <div className="glass-card p-8">
                <h3 className="text-lg font-semibold text-white/80 mb-4 flex items-center gap-2">
                  <Database className="w-5 h-5 text-green-400" /> Tech Stack
                </h3>
                <div className="grid grid-cols-2 gap-4 text-sm">
                  <div>
                    <p className="text-white/40 text-xs uppercase tracking-wider mb-2">Backend</p>
                    <ul className="space-y-1 text-white/60">
                      <li>Python • FastAPI</li>
                      <li>scikit-learn • XGBoost • LightGBM</li>
                      <li>pandas • NumPy</li>
                    </ul>
                  </div>
                  <div>
                    <p className="text-white/40 text-xs uppercase tracking-wider mb-2">Frontend</p>
                    <ul className="space-y-1 text-white/60">
                      <li>Next.js 14 (App Router)</li>
                      <li>Tailwind CSS</li>
                      <li>Recharts • Lucide Icons</li>
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
