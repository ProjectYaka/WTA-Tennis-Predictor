import { useState, useEffect, useRef } from "react";
import { createClient } from "@supabase/supabase-js";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

// ─── Supabase client ──────────────────────────────────────────────────────
const supabase = createClient(
  "https://pgfsaakmusnfdmxcfeab.supabase.co",
  "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InBnZnNhYWttdXNuZmRteGNmZWFiIiwicm9sZSI6ImFub24iLCJpYXQiOjE3ODg5MTU1ODYsImV4cCI6MjEwNDQ5MTU4Nn0.naL17v36-V5UKZ5HR-fzDIPar3_z4Aw0O5FZxS8pkaA"
);

// ─── ML Prediction Engine ─────────────────────────────────────────────────
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

function predictMatch(p1, p2, surface, round = "QF") {
  const s = surface.toLowerCase();
  const s1 = p1[s] ?? p1.hard;
  const s2 = p2[s] ?? p2.hard;
  const rankF   = (Math.log(p2.rank + 1) - Math.log(p1.rank + 1)) * 0.35;
  const surfF   = (s1 - s2) * 0.045;
  const serveF  = ((p1.first_win - p2.first_win) * 0.012 + (p1.aces - p2.aces) * 0.08 - (p1.df - p2.df) * 0.07);
  const retF    = (p1.bp_convert - p2.bp_convert) * 0.012;
  const savedF  = (p1.bp_saved - p2.bp_saved) * 0.008;
  const rallyF  = (p1.rallying - p2.rallying) * 0.018;
  const mentalF = (p1.mental - p2.mental) * 0.015;
  const fitF    = (p1.fitness - p2.fitness) * 0.012;
  const ageF    = (Math.abs(p1.age - 25) < Math.abs(p2.age - 25) ? 0.04 : -0.04);
  const handF   = (p1.hand === "L" ? 0.04 : 0) - (p2.hand === "L" ? 0.04 : 0);
  const ptsF    = Math.log((p1.pts + 1) / (p2.pts + 1)) * 0.08;
  const rMult   = { R128: 0.8, R64: 0.85, R32: 0.9, R16: 0.95, QF: 1.0, SF: 1.05, F: 1.1 }[round] || 1.0;
  const logit   = (rankF + surfF + serveF + retF + savedF + rallyF + mentalF + fitF + ageF + handF + ptsF) * rMult;
  const p1Win   = Math.round(sigmoid(logit) * 100);
  const gap     = Math.abs(p1Win - 50);
  const winner  = p1Win >= 50 ? p1 : p2;
  let score;
  if (gap > 25)      score = `${winner.name.split(" ").pop()} 6-2, 6-1`;
  else if (gap > 15) score = `${winner.name.split(" ").pop()} 6-3, 6-2`;
  else if (gap > 8)  score = `${winner.name.split(" ").pop()} 6-4, 6-3`;
  else if (gap > 3)  score = `${winner.name.split(" ").pop()} 7-5, 6-4`;
  else               score = `${winner.name.split(" ").pop()} 7-6, 6-7, 7-5`;
  const features = [
    { name: "WTA Ranking + Points", p1Val: Math.round((rankF + ptsF) * 50 + 50) },
    { name: "Surface Form",         p1Val: Math.round(surfF * 50 + 50) },
    { name: "Serve Quality",        p1Val: Math.round(serveF * 50 + 50) },
    { name: "Return Game (BP%)",    p1Val: Math.round(retF * 50 + 50) },
    { name: "BP Defense",           p1Val: Math.round(savedF * 50 + 50) },
    { name: "Rally Ability",        p1Val: Math.round(rallyF * 50 + 50) },
    { name: "Mental Toughness",     p1Val: Math.round(mentalF * 50 + 50) },
    { name: "Fitness Level",        p1Val: Math.round(fitF * 50 + 50) },
  ];
  return { p1Win, p2Win: 100 - p1Win, features, score, confidence: gap * 2 };
}

const FLAGS = {BLR:"🇧🇾",POL:"🇵🇱",USA:"🇺🇸",KAZ:"🇰🇿",ITA:"🇮🇹",CZE:"🇨🇿",UKR:"🇺🇦",RUS:"🇷🇺",
  CRO:"🇭🇷",DEN:"🇩🇰",BRA:"🇧🇷",ROU:"🇷🇴",FRA:"🇫🇷",GER:"🇩🇪",ESP:"🇪🇸",AUS:"🇦🇺",
  CHN:"🇨🇳",JPN:"🇯🇵",SRB:"🇷🇸",GBR:"🇬🇧",CAN:"🇨🇦",BEL:"🇧🇪",SUI:"🇨🇭",HUN:"🇭🇺",
  GRE:"🇬🇷",LAT:"🇱🇻",NED:"🇳🇱",SLO:"🇸🇮",ARG:"🇦🇷",MEX:"🇲🇽",COL:"🇨🇴",UZB:"🇺🇿",
  AUT:"🇦🇹",TUR:"🇹🇷",PHI:"🇵🇭",INA:"🇮🇩",NZL:"🇳🇿",THA:"🇹🇭",SVK:"🇸🇰",EGY:"🇪🇬",
  AND:"🇦🇩",GEO:"🇬🇪",EST:"🇪🇪",BUL:"🇧🇬",TPE:"🇹🇼",POR:"🇵🇹",KOR:"🇰🇷"};
const flag = c => FLAGS[c] || "🏳️";
const SURFACES = ["Hard", "Clay", "Grass"];
const ROUNDS = ["R128","R64","R32","R16","QF","SF","F"];
const SURF_COLOR = { Hard: "#3B82F6", Clay: "#EA580C", Grass: "#16A34A" };

export default function App() {
  const [players, setPlayers]   = useState([]);
  const [loading, setLoading]   = useState(true);
  const [p1, setP1]             = useState(null);
  const [p2, setP2]             = useState(null);
  const [q1, setQ1]             = useState("");
  const [q2, setQ2]             = useState("");
  const [drop1, setDrop1]       = useState(false);
  const [drop2, setDrop2]       = useState(false);
  const [surface, setSurface]   = useState("Hard");
  const [round, setRound]       = useState("QF");
  const [result, setResult]     = useState(null);
  const [predicting, setPred]   = useState(false);
  const [anim, setAnim]         = useState(false);
  const [rankFilter, setRankFilter] = useState("");
  const r1 = useRef(null), r2 = useRef(null);

  // Fetch all players from Supabase
  useEffect(() => {
    async function fetchPlayers() {
      const { data, error } = await supabase
        .from("players")
        .select("*")
        .order("rank", { ascending: true });
      if (error) console.error(error);
      else setPlayers(data);
      setLoading(false);
    }
    fetchPlayers();
  }, []);

  useEffect(() => {
    const h = e => {
      if (r1.current && !r1.current.contains(e.target)) setDrop1(false);
      if (r2.current && !r2.current.contains(e.target)) setDrop2(false);
    };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, []);

  const filt1 = players.filter(p => p.name.toLowerCase().includes(q1.toLowerCase())).slice(0, 8);
  const filt2 = players.filter(p => p.name.toLowerCase().includes(q2.toLowerCase())).slice(0, 8);
  const rankFiltered = rankFilter
    ? players.filter(p => p.name.toLowerCase().includes(rankFilter.toLowerCase()) || p.country.toLowerCase().includes(rankFilter.toLowerCase()))
    : players;

  function predict() {
    if (!p1 || !p2) return;
    setPred(true); setAnim(false);
    setTimeout(() => {
      setResult(predictMatch(p1, p2, surface, round));
      setPred(false);
      setTimeout(() => setAnim(true), 50);
    }, 900);
  }

  if (loading) return (
    <div className="min-h-screen bg-[#060810] flex items-center justify-center">
      <div className="text-center">
        <div className="text-4xl mb-4">🎾</div>
        <p className="text-slate-400 text-sm">Loading WTA players from database…</p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#060810] text-slate-100" style={{fontFamily:"'Inter',system-ui,sans-serif"}}>
      <style>{`
        @keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}
        .fade-up{animation:fadeUp .4s ease}
        ::-webkit-scrollbar{width:6px;height:6px}
        ::-webkit-scrollbar-track{background:#111827}
        ::-webkit-scrollbar-thumb{background:#374151;border-radius:3px}
      `}</style>

      {/* Header */}
      <header className="border-b border-slate-800 bg-[#0A0F1E] px-6 py-4 flex items-center gap-4">
        <div className="w-10 h-10 rounded-full flex items-center justify-center text-xl flex-shrink-0"
          style={{background:"linear-gradient(135deg,#F59E0B,#EF4444)"}}>🎾</div>
        <div>
          <h1 className="text-xl font-extrabold tracking-tight"
            style={{background:"linear-gradient(90deg,#F59E0B,#EF4444)",WebkitBackgroundClip:"text",WebkitTextFillColor:"transparent"}}>
            WTA Match Predictor
          </h1>
          <p className="text-xs text-slate-500">ML-Powered · Official Top 200 WTA · 15 June 2026 · Powered by Supabase</p>
        </div>
        <Badge className="ml-auto bg-emerald-900 text-emerald-300 border-emerald-700">
          {players.length} players loaded
        </Badge>
      </header>

      <main className="max-w-5xl mx-auto px-4 py-6">
        <Tabs defaultValue="predict">
          <TabsList className="mb-6 bg-slate-900 border border-slate-800">
            <TabsTrigger value="predict" className="data-[state=active]:bg-gradient-to-r data-[state=active]:from-amber-500 data-[state=active]:to-red-500 data-[state=active]:text-white">🎾 Predict</TabsTrigger>
            <TabsTrigger value="rankings" className="data-[state=active]:bg-slate-700 data-[state=active]:text-white">🏆 Rankings</TabsTrigger>
            <TabsTrigger value="leaders" className="data-[state=active]:bg-slate-700 data-[state=active]:text-white">📊 Leaders</TabsTrigger>
          </TabsList>

          {/* ── PREDICT TAB ── */}
          <TabsContent value="predict">
            {/* Surface + Round */}
            <div className="flex gap-3 mb-5 flex-wrap">
              <Card className="flex-1 min-w-[200px] bg-slate-900 border-slate-800">
                <CardHeader className="pb-2 pt-4 px-4">
                  <CardTitle className="text-xs text-slate-500 uppercase tracking-widest">Surface</CardTitle>
                </CardHeader>
                <CardContent className="px-4 pb-4">
                  <div className="flex gap-2">
                    {SURFACES.map(s => (
                      <Button key={s} size="sm" onClick={() => { setSurface(s); setResult(null); }}
                        className="flex-1 text-xs font-bold"
                        style={{ background: surface === s ? SURF_COLOR[s] : "#1F2937", color: surface === s ? "#fff" : "#9CA3AF", border: `1px solid ${surface === s ? SURF_COLOR[s] : "#374151"}` }}>
                        {s === "Hard" ? "🔵" : s === "Clay" ? "🟠" : "🟢"} {s}
                      </Button>
                    ))}
                  </div>
                </CardContent>
              </Card>
              <Card className="flex-1 min-w-[240px] bg-slate-900 border-slate-800">
                <CardHeader className="pb-2 pt-4 px-4">
                  <CardTitle className="text-xs text-slate-500 uppercase tracking-widest">Round</CardTitle>
                </CardHeader>
                <CardContent className="px-4 pb-4">
                  <div className="flex gap-1 flex-wrap">
                    {ROUNDS.map(r => (
                      <Button key={r} size="sm" onClick={() => { setRound(r); setResult(null); }}
                        className="text-xs font-bold px-3"
                        style={{ background: round === r ? "#78350F" : "#1F2937", color: round === r ? "#FCD34D" : "#9CA3AF", border: `1px solid ${round === r ? "#F59E0B" : "#374151"}` }}>
                        {r}
                      </Button>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </div>

            {/* Player Selectors */}
            <div className="flex gap-4 items-start flex-wrap">
              {/* P1 */}
              <div ref={r1} className="flex-1 min-w-[260px] relative">
                <Card className="bg-slate-900 border-2 transition-colors" style={{borderColor: p1 ? "#F59E0B" : "#1F2937"}}>
                  <CardHeader className="pb-2 pt-3 px-4 border-b border-slate-800">
                    <div className="flex items-center justify-between">
                      <CardTitle className="text-xs font-extrabold text-amber-400">PLAYER 1</CardTitle>
                      {p1 && <span className="text-xs text-slate-500">#{p1.rank} · {p1.pts?.toLocaleString()} pts</span>}
                    </div>
                  </CardHeader>
                  <CardContent className="px-4 py-3">
                    <Input value={q1} onChange={e => { setQ1(e.target.value); setDrop1(true); }} onFocus={() => setDrop1(true)}
                      placeholder="Search player name…" className="bg-transparent border-none shadow-none px-0 text-sm text-slate-100 placeholder:text-slate-600 focus-visible:ring-0" />
                  </CardContent>
                  {p1 && <PlayerCard p={p1} surface={surface} />}
                </Card>
                {drop1 && filt1.length > 0 && (
                  <DropdownList items={filt1.filter(x => x.rank !== p2?.rank)} onPick={x => { setP1(x); setQ1(x.name); setDrop1(false); setResult(null); }} />
                )}
              </div>

              {/* VS */}
              <div className="flex flex-col items-center justify-center pt-14">
                <div className="w-11 h-11 rounded-full flex items-center justify-center font-black text-sm text-white"
                  style={{background:"linear-gradient(135deg,#F59E0B,#EF4444)",boxShadow:"0 0 20px rgba(245,158,11,.3)"}}>VS</div>
              </div>

              {/* P2 */}
              <div ref={r2} className="flex-1 min-w-[260px] relative">
                <Card className="bg-slate-900 border-2 transition-colors" style={{borderColor: p2 ? "#8B5CF6" : "#1F2937"}}>
                  <CardHeader className="pb-2 pt-3 px-4 border-b border-slate-800">
                    <div className="flex items-center justify-between">
                      <CardTitle className="text-xs font-extrabold text-violet-400">PLAYER 2</CardTitle>
                      {p2 && <span className="text-xs text-slate-500">#{p2.rank} · {p2.pts?.toLocaleString()} pts</span>}
                    </div>
                  </CardHeader>
                  <CardContent className="px-4 py-3">
                    <Input value={q2} onChange={e => { setQ2(e.target.value); setDrop2(true); }} onFocus={() => setDrop2(true)}
                      placeholder="Search player name…" className="bg-transparent border-none shadow-none px-0 text-sm text-slate-100 placeholder:text-slate-600 focus-visible:ring-0" />
                  </CardContent>
                  {p2 && <PlayerCard p={p2} surface={surface} />}
                </Card>
                {drop2 && filt2.length > 0 && (
                  <DropdownList items={filt2.filter(x => x.rank !== p1?.rank)} onPick={x => { setP2(x); setQ2(x.name); setDrop2(false); setResult(null); }} />
                )}
              </div>
            </div>

            {/* Predict Button */}
            <div className="text-center mt-6">
              <Button onClick={predict} disabled={!p1 || !p2 || predicting} size="lg"
                className="px-12 font-extrabold text-base text-white"
                style={{background: p1 && p2 ? "linear-gradient(135deg,#F59E0B,#EF4444)" : "#1F2937", boxShadow: p1 && p2 ? "0 4px 24px rgba(239,68,68,.3)" : "none"}}>
                {predicting ? "⚙️ Analysing Match…" : "🎾 Predict Match Outcome"}
              </Button>
              {(!p1 || !p2) && <p className="text-xs text-slate-600 mt-2">Select two players to generate prediction</p>}
            </div>

            {/* Result */}
            {result && anim && (
              <div className="mt-6 fade-up space-y-4">
                {/* Win prob */}
                <Card className="bg-slate-900 border-slate-700 overflow-hidden">
                  <div className="px-6 py-3 text-center border-b border-slate-800"
                    style={{background: `${SURF_COLOR[surface]}15`}}>
                    <div className="text-xs font-bold uppercase tracking-widest mb-1" style={{color: SURF_COLOR[surface]}}>
                      {surface} Court · {round} Prediction
                    </div>
                    <div className="text-sm text-slate-400">Predicted Score: <span className="text-slate-200 font-bold">{result.score}</span></div>
                  </div>
                  <CardContent className="px-6 py-5">
                    <div className="flex items-center gap-6">
                      <div className="text-center flex-1">
                        <div className="text-xs text-slate-400 mb-1">{flag(p1.country)} {p1.name}</div>
                        <div className="text-5xl font-black leading-none" style={{color: result.p1Win >= 50 ? "#F59E0B" : "#4B5563"}}>{result.p1Win}%</div>
                        <div className="text-xs text-slate-600 mt-1">WIN PROBABILITY</div>
                        {result.p1Win >= 50 && <Badge className="mt-2 bg-amber-900 text-amber-300 border-amber-700">PREDICTED WINNER</Badge>}
                      </div>
                      <div className="text-2xl text-slate-700">⚡</div>
                      <div className="text-center flex-1">
                        <div className="text-xs text-slate-400 mb-1">{flag(p2.country)} {p2.name}</div>
                        <div className="text-5xl font-black leading-none" style={{color: result.p2Win >= 50 ? "#8B5CF6" : "#4B5563"}}>{result.p2Win}%</div>
                        <div className="text-xs text-slate-600 mt-1">WIN PROBABILITY</div>
                        {result.p2Win >= 50 && <Badge className="mt-2 bg-violet-900 text-violet-300 border-violet-700">PREDICTED WINNER</Badge>}
                      </div>
                    </div>
                    <div className="mt-5 h-2 rounded-full bg-slate-800 overflow-hidden">
                      <div className="h-full rounded-full transition-all duration-1000"
                        style={{width:`${result.p1Win}%`,background:"linear-gradient(90deg,#F59E0B,#EF4444)"}} />
                    </div>
                    <div className="flex justify-between mt-2 text-xs text-slate-600">
                      <span>{p1.name.split(" ").pop()}</span>
                      <span className="font-bold" style={{color: result.confidence > 30 ? "#22C55E" : result.confidence > 15 ? "#F59E0B" : "#EF4444"}}>
                        Confidence: {result.confidence > 30 ? "High ✓" : result.confidence > 15 ? "Medium" : "Low"} ({Math.round(result.confidence)}%)
                      </span>
                      <span>{p2.name.split(" ").pop()}</span>
                    </div>
                  </CardContent>
                </Card>

                {/* Feature breakdown */}
                <Card className="bg-slate-900 border-slate-800">
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm">📊 Feature Breakdown — Who Has the Edge?</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-3">
                    {result.features.map(f => {
                      const edge = f.p1Val - 50;
                      const col = edge > 0 ? "#F59E0B" : "#8B5CF6";
                      const pct = Math.min(Math.abs(edge), 50);
                      const adv = edge > 2 ? `▲ ${p1.name.split(" ").pop()}` : edge < -2 ? `▲ ${p2.name.split(" ").pop()}` : "Even";
                      return (
                        <div key={f.name}>
                          <div className="flex justify-between text-xs text-slate-400 mb-1">
                            <span>{f.name}</span>
                            <span className="font-bold" style={{color: edge > 2 ? "#F59E0B" : edge < -2 ? "#8B5CF6" : "#6B7280"}}>{adv}</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-800 relative">
                            <div className="absolute top-0 h-full rounded-full opacity-80" style={{
                              width: `${pct * 2}%`, background: col,
                              left: edge > 0 ? `${50 - pct * 2}%` : "50%"
                            }} />
                            <div className="absolute top-0 h-full w-px bg-slate-600" style={{left:"50%"}} />
                          </div>
                        </div>
                      );
                    })}
                    <div className="mt-3 p-3 bg-slate-950 rounded-lg text-xs text-slate-500 leading-relaxed">
                      <b className="text-slate-400">Model:</b> Logistic regression with 11 engineered features. Rankings sourced from official WTA PDF, 15 June 2026. Player data stored in Supabase PostgreSQL.
                    </div>
                  </CardContent>
                </Card>
              </div>
            )}
          </TabsContent>

          {/* ── RANKINGS TAB ── */}
          <TabsContent value="rankings">
            <div className="mb-3 flex gap-3 items-center">
              <Input value={rankFilter} onChange={e => setRankFilter(e.target.value)}
                placeholder="🔍  Filter by name or country…"
                className="bg-slate-900 border-slate-700 text-slate-100 placeholder:text-slate-600" />
              <Badge className="bg-slate-800 text-slate-400 border-slate-700 whitespace-nowrap">{rankFiltered.length} players</Badge>
            </div>
            <Card className="bg-slate-900 border-slate-800 overflow-hidden">
              <CardHeader className="py-3 px-5 border-b border-slate-800">
                <CardTitle className="text-sm flex items-center gap-2">
                  🏆 Official WTA Singles Rankings
                  <Badge className="bg-emerald-900 text-emerald-300 border-emerald-700 text-xs">Supabase · 15 June 2026</Badge>
                </CardTitle>
              </CardHeader>
              <div className="max-h-[580px] overflow-y-auto">
                <Table>
                  <TableHeader className="sticky top-0 bg-slate-950 z-10">
                    <TableRow className="border-slate-800 hover:bg-transparent">
                      {["#","Player","Nat","Pts","Age","H","Hard","Clay","Grass","Aces","Mental"].map(h => (
                        <TableHead key={h} className="text-slate-500 text-xs font-bold uppercase tracking-wide">{h}</TableHead>
                      ))}
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {rankFiltered.map((p, i) => (
                      <TableRow key={p.rank} className="border-slate-800 hover:bg-slate-800 cursor-pointer">
                        <TableCell className="font-black text-sm" style={{color: p.rank <= 3 ? ["#F59E0B","#CBD5E1","#B45309"][p.rank-1] : "#6B7280"}}>{p.rank}</TableCell>
                        <TableCell className="font-semibold text-slate-200">{p.name}</TableCell>
                        <TableCell>{flag(p.country)} <span className="text-xs text-slate-500">{p.country}</span></TableCell>
                        <TableCell className="text-slate-400 text-xs">{p.pts?.toLocaleString()}</TableCell>
                        <TableCell className="text-slate-500 text-xs">{p.age}</TableCell>
                        <TableCell className="font-bold text-xs" style={{color: p.hand === "L" ? "#A78BFA" : "#6B7280"}}>{p.hand}</TableCell>
                        <TableCell><MiniBar val={p.hard} color="#3B82F6" /></TableCell>
                        <TableCell><MiniBar val={p.clay} color="#EA580C" /></TableCell>
                        <TableCell><MiniBar val={p.grass} color="#22C55E" /></TableCell>
                        <TableCell className="text-slate-200 font-semibold text-xs">{p.aces}</TableCell>
                        <TableCell><MiniBar val={p.mental} color="#8B5CF6" /></TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            </Card>
          </TabsContent>

          {/* ── LEADERS TAB ── */}
          <TabsContent value="leaders">
            <div className="grid gap-4" style={{gridTemplateColumns:"repeat(auto-fit,minmax(280px,1fr))"}}>
              <LeaderCard title="🔵 Hard Court Leaders" players={[...players].sort((a,b)=>b.hard-a.hard).slice(0,8)} stat={p=>p.hard} label="Hard%" />
              <LeaderCard title="🟠 Clay Court Queens" players={[...players].sort((a,b)=>b.clay-a.clay).slice(0,8)} stat={p=>p.clay} label="Clay%" />
              <LeaderCard title="🟢 Grass Specialists" players={[...players].sort((a,b)=>b.grass-a.grass).slice(0,8)} stat={p=>p.grass} label="Grass%" />
              <LeaderCard title="⚡ Biggest Servers" players={[...players].sort((a,b)=>b.aces-a.aces).slice(0,8)} stat={p=>p.aces} label="Ace/G" />
              <LeaderCard title="🧠 Mental Toughness" players={[...players].sort((a,b)=>b.mental-a.mental).slice(0,8)} stat={p=>p.mental} label="MTI" />
              <LeaderCard title="🏃 Peak Fitness" players={[...players].sort((a,b)=>b.fitness-a.fitness).slice(0,8)} stat={p=>p.fitness} label="FIT" />
              <LeaderCard title="🔄 Rally Queens" players={[...players].sort((a,b)=>b.rallying-a.rallying).slice(0,8)} stat={p=>p.rallying} label="Rally" />
              <LeaderCard title="💪 BP Converters" players={[...players].sort((a,b)=>b.bp_convert-a.bp_convert).slice(0,8)} stat={p=>p.bp_convert} label="BP%" />
            </div>
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}

function PlayerCard({ p, surface }) {
  const surf = surface.toLowerCase();
  return (
    <div className="px-4 pb-4 pt-3 border-t border-slate-800">
      <div className="text-base font-extrabold text-slate-100 mb-1">{flag(p.country)} {p.name}</div>
      <div className="text-xs text-slate-500 mb-3">Age {p.age} · {p.hand === "R" ? "Right" : "Left"}-handed · {p.country} · WTA #{p.rank}</div>
      <div className="flex gap-2 mb-2">
        {["Hard","Clay","Grass"].map(s => (
          <div key={s} className="flex-1 rounded-lg p-2 text-center" style={{background: surf === s.toLowerCase() ? `${SURF_COLOR[s]}22` : "#1F2937", border: `1px solid ${surf === s.toLowerCase() ? SURF_COLOR[s]+"55" : "transparent"}`}}>
            <div className="text-xs mb-1" style={{color: surf === s.toLowerCase() ? SURF_COLOR[s] : "#6B7280"}}>{s}</div>
            <div className="text-base font-extrabold" style={{color: surf === s.toLowerCase() ? SURF_COLOR[s] : "#CBD5E1"}}>{p[s.toLowerCase()]}%</div>
          </div>
        ))}
      </div>
      <div className="flex gap-2">
        {[{l:"Aces",v:p.aces},{l:"1st Srv",v:p.first_win+"%"},{l:"BP Sv",v:p.bp_saved+"%"},{l:"Mental",v:p.mental}].map(x => (
          <div key={x.l} className="flex-1 bg-slate-800 rounded-md p-1.5 text-center">
            <div className="text-xs text-slate-500">{x.l}</div>
            <div className="text-xs font-bold text-slate-300">{x.v}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function DropdownList({ items, onPick }) {
  return (
    <div className="absolute z-50 top-full left-0 right-0 mt-1 rounded-xl border border-slate-700 bg-slate-800 overflow-hidden shadow-2xl">
      {items.map(p => (
        <div key={p.rank} onClick={() => onPick(p)}
          className="px-4 py-2.5 flex items-center gap-3 cursor-pointer border-b border-slate-700 hover:bg-slate-700 transition-colors">
          <span className="text-xs text-slate-500 w-6 flex-shrink-0">#{p.rank}</span>
          <span className="text-sm text-slate-200 font-semibold">{flag(p.country)} {p.name}</span>
          <span className="ml-auto text-xs text-slate-500">{p.pts?.toLocaleString()} pts</span>
        </div>
      ))}
    </div>
  );
}

function MiniBar({ val, color }) {
  return (
    <div className="flex items-center gap-1.5">
      <div className="flex-1 h-1 rounded-full bg-slate-800 overflow-hidden">
        <div className="h-full rounded-full" style={{width:`${val}%`, background:color}} />
      </div>
      <span className="text-xs text-slate-400 w-6">{val}</span>
    </div>
  );
}

function LeaderCard({ title, players, stat, label }) {
  const medals = ["🥇","🥈","🥉"];
  return (
    <Card className="bg-slate-900 border-slate-800 overflow-hidden">
      <CardHeader className="py-3 px-4 border-b border-slate-800">
        <CardTitle className="text-sm font-bold">{title}</CardTitle>
      </CardHeader>
      <CardContent className="p-0">
        {players.map((p, i) => (
          <div key={p.rank} className="flex items-center gap-3 px-4 py-2.5 border-b border-slate-800 hover:bg-slate-800 transition-colors">
            <span className="text-sm w-5">{medals[i] || <span className="text-slate-600 font-bold text-xs">{i+1}</span>}</span>
            <span className="flex-1 text-sm text-slate-200 font-semibold truncate">{p.name}</span>
            <Badge className="bg-slate-800 text-slate-400 border-slate-700 text-xs">#{p.rank}</Badge>
            <span className="text-sm font-extrabold text-amber-400">{stat(p)}</span>
            <span className="text-xs text-slate-600">{label}</span>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}
