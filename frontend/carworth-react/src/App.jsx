import React, { useEffect, useState } from 'react';
import {
  Home, CircleUserRound, BookOpen, Mail, Calculator, ChartNoAxesCombined,
  Gauge, CheckCircle2, Lightbulb, MapPin, Send, Paperclip, Sun, ArrowRight,
  Bot, Target, ChevronDown, Menu
} from 'lucide-react';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const initial = { brand:'Toyota', model:'Corolla', year:'2020', mileage:'50000', fuel:'Essence', gearbox:'Automatique', city:'Casablanca', condition:'', origin:'', firstOwner:'', sector:'' };

function Sidebar() {
  const [active, setActive] = useState('Accueil');
  const links = [
    [Home,'Accueil'], [CircleUserRound,'À propos'], [BookOpen,'Ressources utiles'], [Mail,'Contact']
  ];
  return <aside className="sidebar">
    <div className="brand"><img src="/images/carworth-logo.png" alt="Logo CarWorth" /><div className="tagline">Know Your Car’s Worth.</div></div>
    <nav>{links.map(([Icon,label])=><button key={label} onClick={()=>setActive(label)} className={active===label?'nav-item active':'nav-item'}><Icon size={20}/><span>{label}</span></button>)}</nav>
    <div className="side-bottom"><Target size={31}/><div>AI-Powered<br/>Car Price Estimation</div></div>
  </aside>;
}

function App() {
  const [form,setForm] = useState(initial);
  const [options,setOptions] = useState(null);
  const [price,setPrice] = useState(null);
  const [apiError,setApiError] = useState('');
  const [busy,setBusy] = useState(false);
  const [tab,setTab] = useState('Par marque');
  const [question,setQuestion] = useState('');
  const [messages,setMessages] = useState([]);
  const [chatBusy,setChatBusy] = useState(false);
  const [chatError,setChatError] = useState('');
  const [dark,setDark] = useState(false);
  const update = (key,value)=>setForm(old=>({...old,[key]:value}));
  useEffect(()=>{
    fetch(`${API_URL}/options`)
      .then(async response=>{
        if(!response.ok) throw new Error(`API indisponible (${response.status})`);
        return response.json();
      })
      .then(data=>{
        setOptions(data);
        const defaults = {brand:'Brand',model:'Model',fuel:'Fuel',gearbox:'Gearbox',city:'Location',condition:'Condition',origin:'Origin',firstOwner:'First Owner',sector:'Sector'};
        setForm(old=>{
          const next={...old};
          Object.entries(defaults).forEach(([field,key])=>{
            const values=data.categories?.[key]||[];
            if(values.length&&!values.includes(next[field])) next[field]=values[0];
          });
          return next;
        });
      })
      .catch(err=>setApiError(err.message));
  },[]);
  const estimate = async ()=>{
    setBusy(true);
    setApiError('');
    try {
      const response=await fetch(`${API_URL}/predict`,{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({
          brand:form.brand, model:form.model, condition:form.condition,
          mileage:Number(String(form.mileage).replace(/\\D/g,''))||0,
          gearbox:form.gearbox, fuel:form.fuel, number_of_doors:5,
          origin:form.origin, first_owner:form.firstOwner,
          location:form.city, sector:form.sector, year:Number(form.year),
          fiscal_power:null, equipment:[]
        })
      });
      const data=await response.json();
      if(!response.ok) throw new Error(data.detail||'La prédiction a échoué.');
      setPrice(data.predicted_price);
    } catch(err) {
      setApiError(err.message||'Impossible de joindre l’API.');
    } finally {
      setBusy(false);
    }
  };
  const send = async ()=>{
    const message=question.trim();
    if(!message||chatBusy) return;
    setQuestion('');
    setChatError('');
    setChatBusy(true);
    const history=messages.flatMap(m=>[
      {role:'user',content:m.q},
      {role:'assistant',content:m.a}
    ]).slice(-16);
    try {
      const response=await fetch(`${API_URL}/chat`,{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({
          message,
          history,
          context:{
            brand:form.brand,
            model:form.model,
            year:Number(form.year),
            mileage:Number(String(form.mileage).replace(/\D/g,''))||0,
            fuel:form.fuel,
            gearbox:form.gearbox,
            location:form.city,
            predicted_price:price
          }
        })
      });
      const data=await response.json();
      if(!response.ok) throw new Error(data.detail||'Le chatbot est indisponible.');
      setMessages(m=>[...m,{q:message,a:data.answer}]);
    } catch(err) {
      setChatError(err.message||'Impossible de joindre le chatbot.');
    } finally {
      setChatBusy(false);
    }
  };
  const bars = tab==='Par marque'
    ? [['Toyota',180,'180k'],['BMW',160,'160k'],['Mercedes',145,'145k'],['Renault',120,'120k'],['Peugeot',110,'110k']]
    : tab==='Par âge' ? [['0–2 ans',190,'190k'],['3–5 ans',160,'160k'],['6–8 ans',125,'125k'],['9–12 ans',90,'90k'],['12+ ans',65,'65k']]
    : [['0–30k',190,'190k'],['30–60k',165,'165k'],['60–90k',135,'135k'],['90–120k',100,'100k'],['120k+',75,'75k']];
  return <div className={dark?'app dark':'app'}>
    <Sidebar/>
    <main className="main">
      <header className="hero">
        <div className="hero-copy"><h1>Car<span>Worth</span></h1><h2>Estimation intelligente des prix automobiles</h2><p>Votre voiture, sa vraie valeur, grâce à l’IA.</p><i/></div>
        <div className="hero-status"><span className="online-dot"/> API Connectée <button aria-label="Changer le thème" onClick={()=>setDark(!dark)}><Sun size={21}/></button></div>
      </header>
      <div className="content">
        <section className="quick-tabs">
          <button className="quick active"><Calculator/><span><b>Estimation</b><small>Calculer le prix</small></span><ArrowRight/></button>
          <button className="quick market"><ChartNoAxesCombined/><span><b>Analyse du marché</b><small>Comprendre les prix</small></span><ArrowRight/></button>
          <button className="quick performance"><Gauge/><span><b>Performance</b><small>Fiabilité du modèle</small></span><ArrowRight/></button>
        </section>

        <section className="dashboard-grid">
          <article className="panel form-panel">
            <div className="panel-heading"><Calculator/><div><h3>Estimation du prix</h3><p>Renseignez les caractéristiques du véhicule</p></div></div>
            <div className="form-grid">
              <label>Marque<select value={form.brand} onChange={e=>update('brand',e.target.value)}>{(options?.categories?.Brand||[]).map(x=><option key={x}>{x}</option>)}</select></label>
              <label>Modèle<select value={form.model} onChange={e=>update('model',e.target.value)}>{(options?.categories?.Model||[]).map(x=><option key={x}>{x}</option>)}</select></label>
              <label>Année<select value={form.year} onChange={e=>update('year',e.target.value)}>{Array.from({length:22},(_,i)=>2026-i).map(x=><option>{x}</option>)}</select></label>
              <label>Kilométrage (km)<input value={form.mileage} onChange={e=>update('mileage',e.target.value)} /></label>
              <label>Carburant<select value={form.fuel} onChange={e=>update('fuel',e.target.value)}>{(options?.categories?.Fuel||[]).map(x=><option key={x}>{x}</option>)}</select></label>
              <label>Boîte de vitesses<select value={form.gearbox} onChange={e=>update('gearbox',e.target.value)}>{(options?.categories?.Gearbox||[]).map(x=><option key={x}>{x}</option>)}</select></label>
              <label className="full">Ville<div className="city-input"><MapPin size={18}/><input list="carworth-cities" value={form.city} onChange={e=>update('city',e.target.value)}/><datalist id="carworth-cities">{(options?.categories?.Location||[]).map(x=><option key={x} value={x}/>)}</datalist></div></label>
            </div>
            <button className="estimate-btn" onClick={estimate} disabled={busy||!options}>{busy?'Estimation en cours…':'✨ Estimer le prix'}</button>
            {apiError&&<p role="alert" className="api-error">{apiError}</p>}
          </article>

          <article className="panel result-panel">
            <div className="result-heading"><CheckCircle2/><h3>Résultat de l’estimation</h3></div>
            <div className="price">{price===null?'—':`${Math.round(price).toLocaleString('fr-FR')} MAD`}</div>
            <div className="range">{price===null?'En attente des informations du véhicule':`Fourchette : ${Math.round(price*.90).toLocaleString('fr-FR')} – ${Math.round(price*1.10).toLocaleString('fr-FR')} MAD`}</div>
            <div className="factors"><h4><Lightbulb/> Facteurs principaux</h4><p><CheckCircle2/> Marque : {form.brand} (+)</p><p><CheckCircle2/> Année : {form.year} (+)</p><p><CheckCircle2/> Kilométrage : {Number(form.mileage||0).toLocaleString('fr-FR')} km (−)</p></div>
            <img className="result-car" src="/images/result-car.jpg" alt="Voiture blanche correspondant à l'illustration de référence"/>
          </article>

          <div className="right-column">
            <article className="panel market-panel">
              <div className="panel-heading"><ChartNoAxesCombined/><div><h3>Analyse du marché</h3><p>Évolution des prix selon différents critères</p></div></div>
              <div className="chart-tabs">{['Par marque','Par âge','Par kilométrage'].map(x=><button className={tab===x?'selected':''} onClick={()=>setTab(x)}>{x}</button>)}</div>
              <div className="chart">
                <div className="y-labels"><span>200k</span><span>150k</span><span>100k</span><span>50k</span><span>0 MAD</span></div>
                <div className="bars">{bars.map(([name,height,label],i)=><div className="bar-wrap"><b>{label}</b><div className={'bar bar-'+i} style={{height:`${height/2.15}%`}}/><small>{name}</small></div>)}</div>
              </div>
            </article>
            <article className="panel performance-panel">
              <div className="performance-title"><Gauge/><h3>Performance du modèle</h3></div>
              <div className="metrics"><div><b>MAE</b><strong>8 250</strong><small>MAD</small></div><div><b>RMSE</b><strong>11 200</strong><small>MAD</small></div><div><b>R²</b><strong>0.87</strong></div><div><b>MAPE</b><strong>5.6%</strong></div></div>
              <button className="report-btn">▥ Voir le rapport détaillé</button>
            </article>
          </div>
        </section>

        <section className="panel assistant">
          <div className="bot-avatar"><Bot size={31}/></div>
          <div className="assistant-body"><div className="assistant-title"><b>Assistant CarWorth</b><span><i/> En ligne</span></div>
            <div className="chat-bubble">Bonjour ! Je suis votre assistant automobile. Je peux vous aider à estimer le prix d’une voiture, comprendre le marché ou interpréter les résultats du modèle. 🚗</div>
            {messages.map(m=><><div className="user-bubble">{m.q}</div><div className="chat-bubble">{m.a}</div></>)}
            {chatError&&<p role="alert" className="api-error">{chatError}</p>}
            <div className="suggestions">{['Pourquoi ce prix ?','Comparer au marché ?','Fiabilité du modèle ?','Me montrer des voitures similaires'].map(x=><button onClick={()=>setQuestion(x)}>{x}</button>)}</div>
            <div className="chat-input"><Paperclip/><input value={question} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>e.key==='Enter'&&send()} placeholder={chatBusy?'Réponse en cours...':'Posez votre question...'}/><button onClick={send} disabled={chatBusy||!question.trim()}><Send/></button></div>
          </div>
          <div className="robot">🤖</div>
        </section>
      </div>
    </main>
  </div>;
}
export default App;
