import { fmtEur, fmtKm, fmtNum } from "./templates.js";

const NNBSP = " ";

const ROUTES = {
  pt: { hub: "precos", model: "preco", avaliar: "avaliar", mercado: "mercado", car: "car",
        metodologia: "metodologia", sobre: "sobre", privacidade: "privacidade",
        arquivo: "historico" },
  de: { hub: "preise", model: "preis", avaliar: "bewerten", mercado: "markt", car: "auto",
        metodologia: "methodik", sobre: "ueber-uns", privacidade: "datenschutz",
        arquivo: "archiv", indice: "marktindex" },
  fr: { hub: "prix", model: "cote", avaliar: "estimer", mercado: "marche", car: "voiture",
        metodologia: "methodologie", sobre: "a-propos", privacidade: "confidentialite",
        arquivo: "archives", indice: "indice-marche" },
  it: { hub: "prezzi", model: "prezzo", avaliar: "valutare", mercado: "mercato", car: "auto",
        metodologia: "metodologia", sobre: "chi-siamo", privacidade: "privacy",
        arquivo: "archivio", indice: "indice-mercato" },
};

const LABELS = {
  de: {
    "Gasolina": "Benzin", "Eléctrico": "Elektro", "Elétrico": "Elektro", "Híbrido": "Hybrid",
    "Híbrido (Gasolina)": "Hybrid (Benzin)", "Híbrido (Diesel)": "Hybrid (Diesel)",
    "Híbrido Plug-in": "Plug-in-Hybrid", "GPL": "Autogas", "GNC": "Erdgas", "Hidrogénio": "Wasserstoff",
    "Manual": "Schaltgetriebe", "Automática": "Automatik",
    "Particular": "Privat", "Profissional": "Händler",
  },
  fr: {
    "Gasolina": "Essence", "Eléctrico": "Électrique", "Elétrico": "Électrique", "Híbrido": "Hybride",
    "Híbrido (Gasolina)": "Hybride (essence)", "Híbrido (Diesel)": "Hybride (diesel)",
    "Híbrido Plug-in": "Hybride rechargeable", "GPL": "GPL", "GNC": "GNV", "Hidrogénio": "Hydrogène",
    "Manual": "Manuelle", "Automática": "Automatique",
    "Particular": "Particulier", "Profissional": "Professionnel",
  },
  it: {
    "Gasolina": "Benzina", "Eléctrico": "Elettrica", "Elétrico": "Elettrica", "Híbrido": "Ibrida",
    "Híbrido (Gasolina)": "Ibrida (benzina)", "Híbrido (Diesel)": "Ibrida (diesel)",
    "Híbrido Plug-in": "Ibrida plug-in", "GPL": "GPL", "GNC": "Metano", "Hidrogénio": "Idrogeno",
    "Manual": "Manuale", "Automática": "Automatico",
    "Particular": "Privato", "Profissional": "Concessionario",
  },
  pt: {},
};

const MONTHS = {
  pt: ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"],
  de: ["Jan.", "Feb.", "März", "Apr.", "Mai", "Juni", "Juli", "Aug.", "Sept.", "Okt.", "Nov.", "Dez."],
  fr: ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."],
  it: ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"],
};

const STRINGS_DE = {
  "nav.mercado": "Markt",
  "nav.hub": "Preise",
  "nav.avaliar": "Bewerten",
  "nav.landing": "So funktioniert es",
  "nav.cta": "Zum Markt",
  "footer.disclaimer": "UNABHÄNGIGE BEWERTUNG&nbsp;· Daten aus öffentlichen Angeboten auf {source}&nbsp;· unverbindliche Richtwerte&nbsp;· kein Händler, kein Vermittler",
  "footer.hub": "Preise nach Modell",
  "footer.avaliar": "Was ist mein Auto wert",
  "footer.mercado": "Angebote unter Marktwert",
  "footer.metodologia": "Methodik",
  "footer.sobre": "Über uns",
  "footer.privacidade": "Datenschutz",
  "footer.altJson": "Daten dieser Seite als JSON",
  "consent.text": "Wir nutzen anonyme Statistiken, um zu sehen, welche Seiten helfen. Ohne sie funktioniert die Seite genauso.",
  "consent.link": "Datenschutz",
  "consent.no": "Ablehnen",
  "consent.yes": "Akzeptieren",
  "geo.hint": "Du bist in Deutschland. Diese Seite gibt es auch mit Preisen aus dem deutschen Markt.",
  "geo.cta": "Zum deutschen Markt",
  "geo.close": "Schließen",
  "common.eyebrow": "UNABHÄNGIGE BEWERTUNG · {source}",
  "common.and": "und",
  "common.or": "oder",
  "common.listings": "Angebote",
  "common.listing_one": "Angebot",
  "common.median": "Median",
  "common.updated": "Stand: {date}",
  "common.provenance": "Stichprobe: {n} · Stand: {date} · Messgröße: {measure} · Quelle: {source}",
  "common.measure": "Verlangter Preis in aktiven Angeboten (Median und P25–P75)",
  "common.unit_active": "aktive Angebote",
  "common.asking_note": "VERLANGTE Preise aus aktiven Angeboten auf {source} – keine erzielten Verkaufspreise. Unverbindlicher Richtwert.",
  "common.crumb_home": "Start",
  "common.crumb_hub": "Preise",
  "common.all_models": "Alle Modelle",
  "common.na": "k. A.",
  "common.years": "Jahre",
  "common.year_one": "Jahr",
  "info.unavailable": "Dienst nicht verfügbar",
  "info.preparing_hub": "Die Preise nach Modell werden gerade aufbereitet. Schau in ein paar Minuten noch einmal vorbei.",
  "info.preparing_models": "Die Marktdaten werden gerade aufbereitet. Schau in ein paar Minuten noch einmal vorbei.",
  "info.deals_unavailable": "Die Angebote konnten gerade nicht geladen werden. Versuche es in ein paar Minuten noch einmal.",
  "info.button": "Zu den Preisen",
  "nf.eyebrow": "FEHLER 404",
  "nf.title": "Diese Seite gibt es nicht",
  "nf.text": "Unter <span class=\"mono\">{path}</span> liegt nichts. Vielleicht ein alter Link oder ein Tippfehler in der Adresse. Alles, was es gibt, findest du von hier aus:",
  "nf.text_nopath": "Vielleicht ein alter Link oder ein Tippfehler in der Adresse. Alles, was es gibt, findest du von hier aus:",
  "nf.hub": "Preise nach Modell",
  "nf.avaliar": "Mein Auto bewerten",
  "nf.mercado": "Markt",
  "nf.popular": "MEISTGESUCHTE MODELLE",
  "nf.title_meta": "Seite nicht gefunden",
  "nf.desc": "Die gesuchte Seite gibt es nicht. Hier findest du die Gebrauchtwagenpreise nach Modell in {country}.",
  "landing.title": "Kostenlose Gebrauchtwagenbewertung für {country}",
  "landing.desc": "Unabhängige, kostenlose Bewertung von Gebrauchtwagen in {country} aus aktiven Angeboten auf {source}: fairer Marktpreis nach Modell und Erstzulassung, Angebote unter Marktwert, Link-Check für jedes Inserat. Zahl nicht zu viel.",
  "landing.eyebrow": "{source} · UNABHÄNGIGE BEWERTUNG · {models} MODELLE",
  "landing.h1": "Bevor du kaufst: Wissen, was das Auto wirklich wert ist.",
  "landing.lede": "Wir vergleichen jedes Angebot auf {source} mit Hunderten ähnlicher Fahrzeuge und sagen dir den fairen Marktpreis – nach Modell, Erstzulassung und Kilometerstand. Unabhängig, ohne Anmeldung, kostenlos.",
  "landing.cta_hub": "Preise nach Modell&nbsp;&nbsp;→",
  "landing.cta_avaliar": "Was ist mein Auto wert?&nbsp;&nbsp;→",
  "landing.note": "Kaufen oder verkaufen · ohne Anmeldung · kostenlos",
  "landing.stat_models": "Modelle mit ausreichender Stichprobe",
  "landing.stat_listings": "aktive Angebote ausgewertet",
  "landing.stat_price": "verlangter Preis im Median",
  "landing.stat_km": "Kilometerstand im Median",
  "landing.steps_label": "SO FUNKTIONIERT ES",
  "landing.step1_t": "Wir lesen {source}",
  "landing.step1_d": "Tausende Gebrauchtwagen-Angebote in {country}, von Händlern und Privatverkäufern, täglich erfasst und aktualisiert.",
  "landing.step2_t": "Wir berechnen den fairen Preis",
  "landing.step2_d": "Für jedes Modell und jede Erstzulassung: der Median der verlangten Preise, die Spanne, in der die Hälfte der Angebote liegt, und ein statistisch geschätzter fairer Wert.",
  "landing.step3_t": "Du verhandelst mit Zahlen",
  "landing.step3_d": "Du gehst mit dem Marktpreis in der Hand zum Angebot – und siehst sofort, welche Inserate unter dem fairen Wert liegen.",
  "landing.cta2_h": "Willst du dein Auto verkaufen?",
  "landing.cta2_p": "Wähle Modell und Erstzulassung und wir zeigen dir, was der Markt gerade verlangt – damit du den Preis nicht zu niedrig ansetzt.",
  "landing.cta2_btn": "Mein Auto bewerten&nbsp;&nbsp;→",
  "landing.indep_h": "Unabhängigkeit ist das Produkt.",
  "landing.indep_p": "Kein Portal sagt dir, dass ein Inserat zu teuer ist. Wir schon: Unser Wert kommt aus den Angeboten und dem Modell, nicht von dem, der zahlt. Wir sind kein Händler und kein Vermittler.",
  "landing.indep_btn": "Angebote unter Marktwert&nbsp;&nbsp;→",
  "landing.org_desc": "Unabhängige Bewertung von Gebrauchtwagen in {country} aus aktiven Angeboten auf {source}.",
  "hub.title": "Gebrauchtwagenpreise in {country} nach Modell",
  "hub.desc": "Median-Preis und Spanne nach Erstzulassung für Gebrauchtwagen in {country}, aus aktiven Angeboten auf {source}. Unabhängige, kostenlose Bewertung pro Modell.",
  "hub.eyebrow": "{n} MODELLE · {source}",
  "hub.h1": "Gebrauchtwagenpreise in {country} nach Modell",
  "hub.lede": "Unabhängige Bewertung aus aktiven Angeboten auf {source}. Wähle das Modell und sieh Median-Preis und Spanne nach Erstzulassung.",
  "hub.cta_avaliar": "DEIN Auto bewerten&nbsp;&nbsp;→",
  "hub.cta_market": "Zum Markt",
  "hub.also": "Außerdem: <a href=\"{method}\">wie wir rechnen</a> · <a href=\"{market}\">Angebote unter Marktwert</a>",
  "hub.chip": "· Median {price} · {n}",
  "model.title": "{brand} {model} gebraucht: Preis {price} ({n} Angebote)",
  "model.title_m": "{brand} {model} gebraucht: Preis {price} im {month} ({n} Angebote)",
  "model.desc": "{brand} {model} gebraucht in {country}: Median-Preis {price} (Spanne {lo}–{hi}) auf Basis von {n} aktiven Angeboten auf {source}. Preise nach Erstzulassung und kostenlose unabhängige Bewertung.",
  "model.h1": "Was ist ein gebrauchter {brand} {model} in {country} wert?",
  "model.lede": "Auf Basis von {n} aktiven Angeboten auf {source} wird für einen gebrauchten {brand} {model} im Median <b>{price}</b> verlangt – das ist nicht der Wert deines konkreten Fahrzeugs, sondern was der Markt heute aufruft. Unabhängiger, unverbindlicher Richtwert.",
  "model.cap_median": "Median-Preis (verlangt)",
  "model.cap_n": "{n} Angebote",
  "model.gauge": "typische Spanne (50 % der Angebote)",
  "model.km_med": "{km} Median",
  "model.gbm_eyebrow": "GESCHÄTZTER FAIRER WERT · MODELL",
  "model.gbm_cap": "Fairer Wert (Median)",
  "model.gbm_range": "geschätzte Spanne",
  "model.gbm_hi": "Der Markt verlangt im Median {price} – im <b>oberen Drittel</b> der fairen Spanne ({band}). Da ist Verhandlungsspielraum; zahl nicht zu viel.",
  "model.gbm_lo": "Der Markt verlangt im Median {price} – im <b>unteren Drittel</b> der fairen Spanne ({band}). Liegt ein Angebot deutlich darunter, prüfe Zustand und Historie.",
  "model.gbm_mid": "Der verlangte Marktpreis ({price}) liegt <b>im Rahmen</b> des geschätzten fairen Werts ({band}).",
  "model.gbm_note": "Schätzung unseres Modells für einen {brand} {model} mit typischem Kilometerstand und typischer Ausstattung – der Zustand deines Fahrzeugs ist nicht berücksichtigt. Für ein konkretes Inserat: <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">Angebot bewerten</a>.",
  "model.insights_h": "Was diese Zahlen über den {brand} {model} sagen",
  "model.table_h": "Preis eines gebrauchten {brand} {model} nach Erstzulassung",
  "model.th_year": "Erstzulassung",
  "model.th_n": "Angebote",
  "model.th_median": "Median (verlangt)",
  "model.th_fair": "Fairer Wert",
  "model.th_range": "Spanne (P25–P75)",
  "model.th_km": "km-Median",
  "model.table_star": "* Baujahre mit wenigen aktiven Angeboten: Median der Angebote der letzten 6 Monate, aktive und bereits beendete.",
  "model.table_thin": "{n} weitere(s) Baujahr(e) mit zu wenigen Angeboten für einen verlässlichen Preis.",
  "model.table_cta": "Du hast einen {brand} {model}{range}? <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">Jetzt bewerten&nbsp;→</a>",
  "model.range_from": " von {range}",
  "model.bridge_h": "Sieh den genauen Preis DEINES Angebots",
  "model.bridge_p": "Das hier ist der Modell-Durchschnitt. Füge den Link zu deinem {brand} {model} auf {source} ein und wir sagen dir, ob dieses konkrete Auto unter, im oder über der fairen Spanne liegt.",
  "model.bridge_btn": "Angebot bewerten&nbsp;&nbsp;→",
  "model.trust": "<b style=\"color:#16181D;\">So lesen wir diese Zahlen.</b> Median und Spanne P25–P75 der <b>verlangten</b> Preise in {n} aktiven Angeboten auf {source} – keine erzielten Verkaufspreise und keine Bewertung deines Fahrzeugs: Kilometerstand, Zustand und Historie verändern den tatsächlichen Wert. <a href=\"{method}\" style=\"color:#177A47;font-weight:600;\">Die Methodik im Detail</a> · <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">mein Angebot bewerten</a>.",
  "model.siblings_h": "WEITERE {brand}-MODELLE",
  "model.all_models": "Alle Modelle ansehen&nbsp;→",
  "model.faq1_q": "Was ist ein gebrauchter {brand} {model} in {country} wert?",
  "model.faq1_a": "Auf Basis von {n} aktiven Angeboten auf {source} wird für einen gebrauchten {brand} {model} im Median {price} verlangt, mit einer typischen Spanne von {lo} bis {hi}. Das ist der heute verlangte Marktpreis, nicht der Wert eines konkreten Fahrzeugs. Unabhängiger, unverbindlicher Richtwert.",
  "model.faq2_q": "Ist der Median-Preis eines {brand} {model} der Verkaufspreis?",
  "model.faq2_a": "Nein. Wir zeigen Median und Spanne der in {n} aktiven Angeboten auf {source} VERLANGTEN Preise, keine erzielten Verkaufspreise. Der tatsächliche Wert hängt von Kilometerstand, Zustand, Ausstattung und Historie ab.",
  "model.faq3_q": "In welcher Preisspanne liegt ein gebrauchter {brand} {model}?",
  "model.faq3_a": "Die Hälfte der auf {source} angebotenen {brand} {model} liegt zwischen {lo} und {hi} (Interquartilsabstand P25–P75){range}. Außerhalb dieser Spanne liegen die 25 % günstigsten und die 25 % teuersten Angebote.",
  "model.faq3_range": ", für die Erstzulassungen {range}",
  "model.faq4_q": "Welcher Kilometerstand ist bei einem angebotenen {brand} {model} typisch?",
  "model.faq4_a": "Der Kilometerstand der angebotenen {brand} {model} liegt im Median bei {km}{range}. Darüber ist ein Preis unter dem Median zu erwarten, darunter ein Preis über dem Median.",
  "model.faq5_q": "Ist der {brand} {model} gerade teuer oder günstig?",
  "model.faq5_a": "Der verlangte Marktpreis ({price}) steht einem geschätzten fairen Wert von {fair} gegenüber (Spanne {lo} bis {hi}), den unser Modell für typischen Kilometerstand und typische Ausstattung berechnet. Für dein konkretes Fahrzeug muss das einzelne Inserat bewertet werden.",
  "model.ds_name": "Preise für {brand} {model} gebraucht in {country}",
  "model.ds_desc": "Statistische Auswertung (Median, P25–P75) von {n} aktiven Angeboten für {brand} {model} auf {source}, nach Erstzulassung.",
  "model.var_asking": "Verlangter Preis (EUR)",
  "model.var_fair": "Geschätzter fairer Wert (EUR)",
  "json.licence": "Zitieren erlaubt mit Quellenangabe Carsbuyer und Datum.",
  "json.measured_note": "VERLANGTE Preise aus aktiven Angeboten auf {source}, keine erzielten Verkaufspreise.",
  "json.measured_window": "VERLANGTE Preise aus Angeboten auf {source} der letzten {days} Tage, aktive und beendete, keine Verkaufspreise.",
  "json.gbm_note": "Schätzung unseres Modells für typische Ausstattung dieses Modells; nur veröffentlicht, wenn sie die in der Methodik beschriebenen Verlässlichkeitsgrenzen erfüllt.",
  "json.coverage_note": "`page` ist die Adresse, die jetzt existiert; ist sie null, sagt `page_absent_because` warum. \"merged_band\" fasst benachbarte Baujahre zusammen und bekommt nie eine eigene Adresse; \"below_year_floor\" ist ein Baujahr mit weniger als {min} Angeboten, das wir absichtlich nicht veröffentlichen. \"outside_publication_wave\" ist ein Baujahr mit ausreichender Stichprobe in einem Modell, das noch nicht in der Veröffentlichungswelle ist - das kommt zurück. Die Zahlen des Baujahres stehen trotzdem hier.",
  "ins.dep_fast": "Verliert schnell an Wert: rund <b>{mine} % pro Jahr</b>, gegenüber {mkt} % im Marktmedian. Ein zwei oder drei Jahre älteres Exemplar spart hier mehr als bei den meisten Modellen.",
  "ins.dep_slow": "Hält den Wert gut: rund <b>{mine} % pro Jahr</b>, gegenüber {mkt} % im Marktmedian. Ein jüngeres Baujahr kostet weniger Aufpreis als bei anderen Modellen – und der Wiederverkauf tut weniger weh.",
  "ins.dep_mid": "Verliert im Markttempo an Wert: rund <b>{mine} % pro Jahr</b> (Marktmedian: {mkt} %).",
  "ins.spread_wide": "Die Preise streuen stark: Die Hälfte der Angebote liegt in einer Spanne von {sp} % um den Median, gegenüber {mkt} % im Markt. Hier zählen Zustand, Kilometerstand und Version mehr als das Modell – der Median allein sagt wenig über das Auto vor dir.",
  "ins.spread_tight": "Die Preise liegen eng beieinander: Die Hälfte der Angebote passt in {sp} % um den Median, gegenüber {mkt} % im Markt. Ein Inserat weit außerhalb dieser Spanne hat fast immer einen Grund – seltene Version, extremer Kilometerstand oder etwas Unausgesprochenes.",
  "ins.km_high": "Der angebotene Kilometerstand ist hoch: <b>{km}</b> im Median gegenüber {mkt} im Markt. Ein Exemplar darunter rechtfertigt einen Preis über dem Median.",
  "ins.km_low": "Der angebotene Kilometerstand ist niedrig: <b>{km}</b> im Median gegenüber {mkt} im Markt – der Median-Preis hier ist also der von wenig gefahrenen Autos.",
  "ins.fuel_mono": "Der Markt dieses Modells ist praktisch komplett {fuel}: <b>{share} % der Angebote</b>. Andere Antriebe tauchen selten auf, und wenn, folgt ihr Preis nicht diesem Median.",
  "ins.step": "Die größte Stufe liegt zwischen <b>{lo} und {hi}</b>: {pct} % Unterschied im Median ({plo} gegenüber {phi}). Wenn das Baujahr für dich nicht entscheidend ist, sparst du hier am meisten auf einmal.",
  "ins.gap_over": "Verlangt wird mehr, als unser geschätzter fairer Wert ({fair}) hergibt – und zwar deutlicher als in diesem Markt üblich. Nimm den Median als Einstiegspreis, nicht als Endpreis.",
  "ins.gap_under": "Verlangt wird weniger als unser geschätzter fairer Wert ({fair}) – deutlicher als sonst üblich. Ein Zeichen für viel Angebot oder gerade schwache Nachfrage.",
  "year.title": "{brand} {model} {year} gebraucht: Preis {price} ({n} Angebote)",
  "year.title_m": "{brand} {model} {year} gebraucht: Preis {price} im {month} ({n} Angebote)",
  "year.desc": "{brand} {model} von {year} gebraucht: Median-Preis {price} ({lo}–{hi}) in {n} {sample} auf {source}{km}. Unabhängige Bewertung, Stand {date}.",
  "year.desc_km": ", {km} im Median",
  "year.eyebrow": "{brand} {model} · {year} · {source}",
  "year.h1": "Was ist ein {brand} {model} von {year} wert?",
  "year.lede": "In den <b>{n} {sample}</b> für {brand} {model} mit Erstzulassung {year} auf {source}{active} liegt der verlangte Preis im Median bei <b>{price}</b>{km}. Das ist, was der Markt heute für genau dieses Baujahr aufruft – keine Bewertung deines Fahrzeugs.",
  "year.lede_active": " ({na} noch aktiv)",
  "year.lede_km": ", bei {km} Kilometerstand im Median",
  "year.sample_active": "aktiven Angeboten",
  "year.sample_window": "Angeboten der letzten {months} Monate",
  "year.sample_note": " Es sind verlangte Preise aus aktiven und bereits beendeten Angeboten, keine Verkaufspreise.",
  "year.cap_median": "Median-Preis (verlangt) · {year}",
  "year.cap_window": " · letzte {months} Monate",
  "year.cap_n": "{n} Angebote",
  "year.cap_age": " · {age} {unit}",
  "year.gauge": "typische Spanne (50 % der Angebote von {year})",
  "year.gbm_cap": "Geschätzter fairer Wert für {year}",
  "year.gbm_range": "Spanne {lo} – {hi}",
  "year.measure": "Verlangter Preis, {brand} {model} mit Erstzulassung {year} (Median und P25–P75)",
  "year.unit_window": "Angebote (aktiv und beendet)",
  "year.step_h": "Lohnt sich ein jüngeres Baujahr?",
  "year.step_newer_sep": "Ein <a href=\"{href}\">{brand} {model} von {ny}</a> kostet im Median {nprice}, <b>{pct} %</b> gegenüber {year}{km}{flat}.",
  "year.step_newer_flat": " – jünger und trotzdem nicht teurer",
  "year.step_newer_overlap": "Ein <a href=\"{href}\">{brand} {model} von {ny}</a> kostet im Median {nprice} gegenüber {price} für {year}, aber die Preisspannen der beiden Baujahre überlappen sich ({year}: {rng}; {ny}: {nrng}){km}. Mit {nn} Angeboten misst dieser Abstand vor allem, welche Autos in jedem Baujahr gerade angeboten werden, nicht, was ein Jahr Erstzulassung wert ist.",
  "year.step_km_less": ", mit {km} weniger auf dem Tacho",
  "year.step_km_more": ", mit {km} mehr auf dem Tacho",
  "year.step_n_same": "{n} Angeboten auf jeder Seite",
  "year.step_n_diff": "{a} und {b} Angeboten auf den beiden Seiten",
  "year.step_older_none": "Der Schritt zurück auf <a href=\"{href}\">{oy}</a> spart nichts: Der Median dieses Baujahres liegt bei {oprice}, {same}{km}. Zwischen diesen beiden Baujahren bestimmt das Auto den Preis, nicht die Zulassung.",
  "year.step_older_same": "genauso viel wie {year}",
  "year.step_older_above": "über dem von {year}",
  "year.step_older_sep": "Der Schritt zurück auf <a href=\"{href}\">{oy}</a> spart rund <b>{save} %</b> (Median {oprice}){km}.",
  "year.step_older_overlap": "Der Schritt zurück auf <a href=\"{href}\">{oy}</a> senkt den Median um <b>{save} %</b> ({oprice}){km}, aber die Spannen der beiden Baujahre überlappen sich ({oy}: {orng}; {year}: {rng}): Es gibt Exemplare von {oy}, die mehr kosten als ein Großteil der von {year}.",
  "year.step_fit": "Über die gesamte Baureihe des {brand} {model} gemessen ({series}) ist ein Jahr Alter rund <b>{rate} %</b> wert{vs}.",
  "year.step_fit_vs": ", gegenüber {pct} % zwischen {year} und {ny}",
  "year.step_series": "{n} Baujahre mit Stichprobe, von {from} bis {to}",
  "year.step_share": "Das Baujahr {year} macht <b>{share} %</b> aller angebotenen {brand} {model} aus ({n} von {total} Angeboten){tail}.",
  "year.share_many": " – eines der Baujahre mit der größten Auswahl",
  "year.share_few": " – wenig Angebot, rechne mit weniger Spielraum bei der Auswahl",
  "year.table_h": "{brand} {model}: benachbarte Baujahre",
  "year.th_range": "P25–P75",
  "year.all_years": "Alle Baujahre des {brand} {model} ansehen&nbsp;→",
  "year.nav_label": "WEITERE BAUJAHRE MIT AUSREICHENDER STICHPROBE",
  "year.cta_h": "Du hast einen {brand} {model} von {year}?",
  "year.cta_p": "Die Hälfte der {n} Angebote von {year} liegt zwischen {lo} und {hi}. Füge den Link zu deinem Inserat ein und wir sagen dir, wo es liegt – Kilometerstand, Version und Zustand eingerechnet.",
  "year.cta_btn": "Meinen {year} bewerten&nbsp;&nbsp;→",
  "year.links": "<a href=\"{model_url}\">Preise für {brand} {model} nach Erstzulassung</a> · <a href=\"{method}\">Wie wir rechnen</a> · <a href=\"{hub}\">Alle Modelle</a>",
  "year.faq1_q": "Was ist ein {brand} {model} von {year} in {country} wert?",
  "year.faq1_a": "In den {n} {sample} für {brand} {model} mit Erstzulassung {year} auf {source} liegt der verlangte Preis im Median bei {price}, die Hälfte der Angebote zwischen {lo} und {hi}.{note} Es sind verlangte Preise aus aktiven Angeboten, keine erzielten Verkaufspreise.",
  "year.faq2_q": "Welcher Kilometerstand ist bei einem {brand} {model} von {year} typisch?",
  "year.faq2_a": "Der Kilometerstand der angebotenen {brand} {model} von {year} liegt im Median bei {km}. Ein Exemplar deutlich darunter rechtfertigt einen Preis über dem Median des Baujahres, und umgekehrt.",
  "year.faq3_q": "Lohnt sich ein {brand} {model} von {ny} statt von {year}?",
  "year.faq3_a_sep": "Ein {brand} {model} von {ny} kostet im Median {nprice}, also {pct} % gegenüber den {price} für {year}. Der Aufpreis lohnt sich, wenn Kilometerstand und Zustand mitziehen; sonst zahlst du für das Jahr in den Papieren.",
  "year.faq3_a_overlap": "Für einen {brand} {model} von {ny} werden im Median {nprice} verlangt, für {year} {price}, aber die Preisspannen überlappen sich ({year}: {lo} bis {hi}; {ny}: {nlo} bis {nhi}), bei {n} und {nn} aktiven Angeboten. Zwischen diesen beiden Baujahren kommt der Preisunterschied vor allem davon, welche Autos gerade angeboten werden – die Entscheidung fällt am konkreten Exemplar (Kilometerstand, Version, Zustand), nicht am Baujahr.{fit}",
  "year.faq3_fit": " Über die gesamte Baureihe gemessen ({n} Baujahre mit Stichprobe) ist ein Jahr Alter rund {rate} % wert.",
  "year.faq4_q": "Ist ein {brand} {model} von {year} für {price} teuer?",
  "year.faq4_a": "Für das Baujahr {year} schätzen wir einen fairen Wert von {fair} (Spanne {lo} bis {hi}) auf Basis der typischen Merkmale der Exemplare dieses Jahres. Der verlangte Median-Preis liegt bei {price}. Ein konkretes Auto kann je nach Kilometerstand, Version und Historie darüber oder darunter liegen.",
  "year.ds_name": "Preise für {brand} {model} von {year} in {country}",
  "year.ds_desc": "Median und Interquartilsabstand der verlangten Preise in {n} {sample} für {brand} {model} mit Erstzulassung {year} auf {source}.",
  "av.title": "Was ist mein Auto wert? Kostenlose Gebrauchtwagenbewertung",
  "av.desc": "Füge den Link zu einem Angebot auf {source} ein und erfahre den fairen Preis des Autos und wie viel du sparst oder zu viel zahlst. Unabhängige, kostenlose Bewertung ohne Anmeldung.",
  "av.eyebrow": "UNABHÄNGIGE BEWERTUNG · {source}",
  "av.h1": "Was ist dein Gebrauchtwagen wert?",
  "av.lede": "Füge den Link zu einem beliebigen Angebot auf {source} ein und wir sagen dir den fairen Marktpreis und wie viel du sparst – oder zu viel zahlst. Kostenlos, ohne Anmeldung.",
  "av.placeholder": "Link zum Angebot auf {source} einfügen",
  "av.btn": "Bewerten&nbsp;&nbsp;→",
  "av.note": "Unverbindlicher Richtwert · unabhängig · kein Händler, kein Vermittler",
  "av.notfound": "Dieses Angebot haben wir noch nicht in unserer Datenbank. Wir erfassen nur einen Teil der aktiven Angebote auf {source} – prüfe den Link oder wähle unten Modell und Erstzulassung.",
  "av.spec_h": "Kein Inserat? Wähle dein Auto",
  "av.spec_model": "Modell…",
  "av.spec_year": "Erstzulassung",
  "av.spec_btn": "Schätzen&nbsp;→",
  "av.spec_note": "Schätzung über den Marktmedian von Modell und Erstzulassung. Für dein genaues Auto: Link zum Angebot oben einfügen.",
  "av.res_cap_median": "Median-Preis (verlangt)",
  "av.res_cap_range": "typische Spanne",
  "av.res_gauge": "typische Spanne (P25–P75)",
  "av.res_caveat_year": "Keine ausreichende Stichprobe für {year} – wir zeigen den Median des Modells (alle Baujahre).",
  "av.res_caveat_window": "Wenige aktive Angebote für dieses Baujahr: Median der letzten {months} Monate, aktive und bereits beendete.",
  "av.res_sell": "Verkauft sich im Median in ~{days} Tagen auf {source}.",
  "av.res_btn_year": "Preis nach Erstzulassung&nbsp;→",
  "av.res_btn_paste": "Du hast das Inserat? Link einfügen",
  "av.res_foot": "VERLANGTE Preise aus aktiven Angeboten auf {source} – unverbindlicher Richtwert, nicht der Wert deines konkreten Fahrzeugs.",
  "av.v_cap_price": "Verlangter Preis",
  "av.v_cap_fair": "Fair (Median)",
  "av.v_above": "🔴 ÜBER DEM MARKT",
  "av.v_below": "🟢 UNTER DEM MARKT",
  "av.v_within": "🟢 FAIRER PREIS",
  "av.v_line_above": "du zahlst {amount} über dem fairen Wert",
  "av.v_line_below": "du sparst {amount} gegenüber dem fairen Wert",
  "av.v_line_within_pos": "du sparst {amount} gegenüber dem Median",
  "av.v_line_within": "innerhalb der Marktspanne",
  "av.v_gauge": "faire Marktspanne",
  "av.v_sell": "Autos dieses Modells verkaufen sich im Median in <b style=\"color:#16181D;\">~{days} Tagen</b>.",
  "av.v_open": "Zum Angebot&nbsp;&nbsp;↗",
  "av.v_model": "Preise dieses Modells nach Erstzulassung&nbsp;→",
  "av.v_another": "Anderes Auto bewerten",
  "av.v_market": "Angebote unter Marktwert&nbsp;→",
  "av.v_foot": "Schätzung aus vergleichbaren Angeboten in {country} · unabhängige Bewertung, wir sind nicht der Verkäufer.",
  "av.v_title": "{title}: fairer Preis und Bewertung",
  "av.v_fallback": "Fahrzeug",
  "av.cta_h": "Willst du dein Auto verkaufen?",
  "av.cta_p": "Wähle oben Modell und Erstzulassung: Du siehst, was der Markt gerade verlangt, bevor du dein Inserat einstellst.",
  "av.cta_btn": "Mein Auto auswählen&nbsp;&nbsp;→",
  "av.app_name": "Gebrauchtwagenbewertung",
  "av.app_desc": "Füge den Link zu einem Gebrauchtwagen-Angebot auf {source} ein und erhalte den geschätzten fairen Preis und die Abweichung vom Markt.",
  "av.feat1": "Geschätzter fairer Preis für das konkrete Angebot",
  "av.feat2": "Abweichung vom verlangten Preis",
  "av.feat3": "Median-Preis des Modells und der Erstzulassung",
  "av.faq1_q": "Was ist mein Gebrauchtwagen in {country} wert?",
  "av.faq1_a": "Füge den Link zum Angebot auf {source} ein und du bekommst den geschätzten fairen Wert für genau dieses Fahrzeug, mit seinem Kilometerstand, Baujahr und seiner Version, dazu den Median-Preis, der für dasselbe Modell am Markt verlangt wird. Ohne Inserat wählst du Modell und Erstzulassung und siehst den Marktmedian.",
  "av.faq2_q": "Ist die Bewertung kostenlos?",
  "av.faq2_a": "Ja. Die Bewertung eines Angebots und die Preise nach Modell sind kostenlos und ohne Anmeldung. Niemand zahlt dafür, besser bewertet zu werden.",
  "av.faq3_q": "Woher kommen die Werte?",
  "av.faq3_a": "Aus aktiven Gebrauchtwagen-Angeboten auf {source}, täglich erfasst, von Händlern und Privatverkäufern. Wir arbeiten mit verlangten Preisen, mit Median und Interquartilsabstand, und mit einem statistischen Modell für den fairen Wert. Die vollständige Methodik ist veröffentlicht.",
  "av.crumb": "Mein Auto bewerten",
  "car.back": "‹ Zurück zum Markt",
  "car.desc": "{title}: verlangter Preis, faire Marktspanne und der Abstand zum Median – für dieses Angebot auf {source}.",
  "car.signals_h": "Das Angebot im Detail",
  "car.sig_km": "Kilometerstand",
  "car.sig_seller": "Verkäufer",
  "car.sig_days": "Tage im Markt",
  "car.sig_discount": "Abstand zum Median",
  "car.sig_damage": "Schadensschwere",
  "car.sig_photo": "Schaden auf Fotos",
  "car.sig_sample": "Vergleichsangebote",
  "car.ph_alt": "{title} – Foto {n}",
  "car.ph_badge": "FOTO AUS DEM INSERAT",
  "car.ph_prev": "Vorheriges Foto",
  "car.ph_next": "Nächstes Foto",
  "car.ph_dialog": "Fotos aus dem Inserat",
  "car.ph_close": "Schließen",
  "car.ph_zoom": "⤢ Zum Vergrößern klicken",
  "feed.region_all": "Alle Regionen",
  "feed.region_h": "Nach Region",
  "arch.crumb": "Archiv",
  "arch.title": "Archiv der Gebrauchtwagenpreise in {country}",
  "arch.desc": "Eingefrorene Wochenschnitte der Gebrauchtwagenpreise in {country}, pro Modell und Baujahr. Dauerhafte JSON-Adressen, um eine Zahl mit dem Datum zu zitieren, an dem sie galt.",
  "arch.eyebrow": "ARCHIV · {n} WOCHEN",
  "arch.h1": "Datiertes Archiv: die Zahlen, wie sie in jener Woche standen",
  "arch.p1": "Die Preisseiten zeigen den Markt von heute, und heute ändert sich. Ein Median von letzter Woche ist nicht mehr der, der jetzt dasteht - das lässt ein Zitat falsch aussehen, obwohl es nur gealtert ist.",
  "arch.p2": "Deshalb friert jede Woche hier ein. Diese Adressen ändern sich nicht mehr: zitiere die Zahl mit der Woche, und das Zitat stimmt auch in einem Jahr noch.",
  "arch.latest": "Jüngste Woche: {url}",
  "arch.empty": "Noch keine archivierte Woche - die erste wird beim nächsten Wochenschnitt geschrieben.",
  "arch.weeks_h": "Verfügbare Wochen",
  "arch.col_week": "Woche",
  "arch.col_full": "vollständiger Schnitt",
  "arch.col_model": "ein Modell",
  "arch.cut_h": "Was in jedem Schnitt steckt",
  "arch.cut_p": "Pro Modell: verlangter Median, Interquartilsspanne, Zahl der aktiven Angebote und Median-Kilometerstand; dasselbe pro Baujahr. Es sind <strong>verlangte Preise</strong> aus aktiven Angeboten auf {source}, keine erzielten Verkaufspreise - die <a href=\"{method}\">Methodik</a> erklärt den Unterschied.",
  "arch.cut_p2": "Jede Antwort trägt <span class=\"mono\">week</span>, <span class=\"mono\">date</span> und <span class=\"mono\">built_at</span>, damit das Datum des Zitats nicht davon abhängt, wer zitiert.",
  "arch.note": "In dieser Woche eingefrorene Werte. Sie ändern sich nicht: zitiere sie mit dem Datum.",
  "arch.ds_name": "Wochenarchiv der Gebrauchtwagenpreise in {country}",
  "idx.crumb": "Marktindex",
  "idx.title": "Marktindex für Gebrauchtwagen in {country}",
  "idx.desc": "Wie sich der Gebrauchtwagenmarkt in {country} Woche für Woche bewegt: Median der verlangten Preise, Zahl der aktiven Angebote und Median-Kilometerstand, aus {source}.",
  "idx.eyebrow": "MARKTINDEX · {week}",
  "idx.h1": "Der Markt, Woche für Woche",
  "idx.lede": "Eine Preisseite zeigt den Stand von heute. Diese Seite zeigt die Bewegung: jede Woche ein Schnitt, und jeder bleibt, wie er war.",
  "idx.stat_models": "Modelle",
  "idx.stat_listings": "aktive Angebote",
  "idx.stat_price": "Median-Preis",
  "idx.stat_km": "Median-Kilometerstand",
  "idx.weeks_h": "Wochen",
  "idx.col_week": "Woche",
  "idx.col_price": "Median-Preis",
  "idx.col_listings": "Angebote",
  "idx.months_h": "Monatsschnitte",
  "idx.gap": "Fehlende Wochen: {weeks}. Eine Lücke bleibt sichtbar - eine Zeile aus Nullen sähe aus wie ein Markt, den es nicht mehr gibt.",
  "idx.foot": "Verlangte Preise aus aktiven Angeboten auf {source}, keine erzielten Verkaufspreise.",
  "idx.month_h1": "Der Markt im {month}",
  "idx.month_desc": "Monatsschnitt des Gebrauchtwagenmarkts in {country}: {month}.",
  "idx.back": "‹ Zurück zum Index",
  "feed.title": "Gebrauchtwagen unter Marktwert in {country} ({source})",
  "feed.desc": "Gebrauchtwagen auf {source} unter dem fairen Marktpreis, mit Ersparnis gegenüber dem Median, Verkäufertyp und Region. Unabhängige Bewertung, mehrmals täglich aktualisiert.",
  "feed.h1": "Gebrauchtwagen unter Marktwert",
  "feed.sub": "{country} · {n} Angebote, die mehr wert sind, als sie kosten",
  "feed.sub_one": "{country} · 1 Angebot, das mehr wert ist, als es kostet",
  "feed.empty_title": "Gerade keine Angebote unter Marktwert",
  "feed.empty_p": "Im Moment liegt kein Angebot unter dem fairen Preis – die Liste erneuert sich über den Tag. Bis dahin: Füge den Link zu einem beliebigen Angebot bei „Bewerten“ ein.",
  "feed.saving": "du sparst {amount}",
  "feed.fair": "fair {price}",
  "feed.open": "Zum Angebot&nbsp;&nbsp;↗",
  "feed.days": "{d} Tage online",
  "feed.day_one": "1 Tag online",
  "feed.models_h": "MARKTPREIS DER MODELLE MIT ANGEBOTEN UNTER MARKTWERT",
  "feed.chip": "Median {price}",
  "feed.chip_count": " · {n} Angebote",
  "feed.prov": "Aktive Angebote erfasst bis {date} · Quelle: {source}",
  "feed.crumb": "Angebote unter Marktwert",
  "feed.seller_unknown": "Verkäufer unbekannt",
  "method.title": "Methodik: So berechnen wir die Preise",
  "method.desc": "Woher die Daten kommen, was Median und Spanne P25–P75 bedeuten, wann wir einen geschätzten fairen Wert veröffentlichen und wann wir ihn zurückhalten. Die vollständige Methodik von Carsbuyer für {country}.",
  "method.h1": "So berechnen wir die Preise",
  "method.intro": "Keine Blackbox: Hier steht, woher die Zahlen kommen, was jede einzelne misst und in welchen Fällen wir lieber nichts zeigen als einen schwachen Wert.",
  "method.s1_h": "1. Woher die Daten kommen",
  "method.s1_p": "Wir erfassen täglich die Gebrauchtwagen-Angebote auf <b>{source}</b> und speichern den Verlauf jedes Inserats: Preis, Preisänderungen und den Tag, an dem es verschwindet. <b>Händler und Privatverkäufer</b> sind beide enthalten – der Verkäufertyp steht an jedem Angebot, das wir zeigen. In die Berechnung gehen nur zum Zeitpunkt der Auswertung <b>aktive</b> Angebote ein{today}. Wir kaufen und verkaufen keine Autos, sind kein Händler und werden von keinem Verkäufer bezahlt.",
  "method.s1_today": "; heute sind das {listings} Angebote in {models} Modellen",
  "method.s2_h": "2. Was hier ein „Preis“ ist",
  "method.s2_p": "Es ist der <b>verlangte Preis</b> in einem aktiven Angebot – nicht der Preis, zu dem das Auto verkauft wurde. Transaktionspreise veröffentlicht niemand, und sie zu erfinden wäre schlechter, als zu sagen, was wir haben. Verlangte Preise und Verkaufspreise sind nicht dasselbe: Die Differenz ist meist der Verhandlungsspielraum, und der ist bei Händlern und Privatverkäufern unterschiedlich groß.",
  "method.s3_h": "3. Median und Spanne, nie eine Zahl allein",
  "method.s3_p": "Für jedes Modell zeigen wir den <b>Median</b> (den Wert, der die Angebote in zwei Hälften teilt) und den <b>Interquartilsabstand P25–P75</b>, in dem die Hälfte der Angebote liegt. Median statt Durchschnitt, weil ein einzelner Sammlerwagen oder ein Inserat mit symbolischem Preis einen Durchschnitt zerstört und einen Median nicht bewegt. Die Spanne steht immer dabei: Ein Median ohne Streuung täuscht eine Genauigkeit vor, die es nicht gibt.",
  "method.s4_h": "4. Wann eine Seite existiert",
  "method.s4_p": "Eine Zahl wird nur veröffentlicht, wenn die Stichprobe dahinter etwas bedeutet:",
  "method.s4_li1": "<b>20 aktive Angebote</b> – Minimum, damit ein Modell eine Seite <b>bekommt</b>. Einmal veröffentlicht, bleibt sie, solange mindestens <b>14</b> da sind: Der Bestand eines Modells schwankt von Tag zu Tag, und eine Adresse, die mit jedem Inserat mehr oder weniger stirbt und aufersteht, ist schlechter als 14 zu veröffentlichen und 14 zu sagen. Die Zahl der Angebote hinter jedem Median ist immer sichtbar.",
  "method.s4_li2": "<b>5 Angebote</b> – Minimum für eine Zeile pro Erstzulassung in der Tabelle. Dünnere Baujahre werden zu Spannen von zwei oder mehr Jahren zusammengefasst oder weggelassen und unter der Tabelle gezählt.",
  "method.s4_li3": "<b>{min} Angebote</b> – Minimum, damit ein Baujahr eine <b>eigene Seite</b> bekommt. Darunter bewegt ein einzelnes ungewöhnliches Inserat den Median stärker als der Unterschied zwischen Baujahren, den wir behaupten würden.",
  "method.s5_h": "5. Der „geschätzte faire Wert“",
  "method.s5_p1": "Zusätzlich zu den verlangten Preisen trainieren wir ein statistisches Modell – <i>Gradient Boosting</i>, eine Summe vieler Entscheidungsbäume, von denen jeder den Fehler der vorherigen korrigiert – auf allen erfassten Angeboten mit Preis, einschließlich der bereits vom Markt verschwundenen. Es liest Marke, Modell, Erstzulassung, Kilometerstand, Hubraum, Leistung, Kraftstoff, Getriebe, Version und Region und gibt einen Wert mit einer Bandbreite zurück, nie eine nackte Zahl. Auf den Modellseiten ist dieser Wert der <b>Median der Schätzungen für die echten Angebote</b> dieses Modells – nicht die Schätzung für ein erfundenes Durchschnittsauto.",
  "method.s5_p2": "Zwei Regeln werden nicht gelernt, sondern erzwungen: <b>Ein Jahr mehr Alter erhöht den Wert nie</b> und <b>mehr Kilometer erhöhen ihn nie</b>, bei sonst gleichen Merkmalen. Das Modell lernt auf dem <b>Logarithmus</b> des Preises, damit der Fehler in Prozent zählt: 1.000 € Fehler bei einem Auto für 3.000 € sind etwas anderes als 1.000 € bei einem für 30.000 €.",
  "method.s5_p3": "Wir veröffentlichen die Schätzung nicht immer. Sie wird <b>zurückgehalten</b>, wenn:",
  "method.s5_li1": "der Preis unter <b>5.000 €</b> liegt – am unteren Ende des Marktes überschätzt das Modell systematisch;",
  "method.s5_li2": "der Preis über <b>45.000 €</b> liegt – am oberen Ende sättigt das Modell und sehr unterschiedliche Autos fallen auf denselben Wert;",
  "method.s5_li3": "die Schätzung zu stark von den echten Angeboten abweicht (außerhalb von 0,70x bis 1,40x des verlangten Medians oder außerhalb des Kontexts der Spanne P25–P75);",
  "method.s5_li4": "in den Angeboten zu wenige Merkmale stehen, als dass das Modell Versionen unterscheiden könnte.",
  "method.s5_p4": "In diesen Fällen zeigt die Seite nur die verlangten Preise. Lieber eine Seite mit weniger Zahlen als eine Seite mit einer falschen Zahl. Was das Modell nicht sieht: Kupplung, Wartungshistorie, Unfallschäden, Reifen. <b>Zwei Autos mit demselben Datenblatt bekommen dieselbe Schätzung, auch wenn eines ein neues Getriebe braucht.</b> Deshalb ist die Schätzung ein Ausgangspunkt fürs Verhandeln – nie die Bewertung eines konkreten Fahrzeugs.",
  "method.s6_h": "6. Was das hier nicht tut",
  "method.s6_li1": "Es bewertet nicht <b>dein</b> Fahrzeug. Der Median eines Modells kennt weder deine Historie noch deine Ausstattung noch den Zustand deiner Kupplung. Für das konkrete Auto: <a href=\"{avaliar}\">Angebot bewerten</a>.",
  "method.s6_li2": "Es erfasst keine Autos, die außerhalb von {source} verkauft werden (Händler mit eigenem Bestand, geschlossene Gruppen, Auktionen).",
  "method.s6_li3": "Es ist keine Finanzberatung und keine Bewertung für rechtliche oder Versicherungszwecke.",
  "method.lic_h": "7. Weiterverwendung und Quellenangabe",
  "method.lic_p": "Die Zahlen auf diesen Seiten sind unsere eigenen Statistiken, berechnet aus öffentlichen Angeboten auf {source}. <b>Du darfst sie zitieren und weiterverwenden</b>, sofern die Quelle Carsbuyer genannt und das Erfassungsdatum angegeben wird: Der Median eines Modells ändert sich mit der Zeit, und ein Zitat ohne Datum ist nicht mehr überprüfbar. Jede Modellseite liefert denselben Inhalt als JSON, wenn du <b>.json</b> an die Adresse anhängst.",
  "method.crumb": "Methodik",
  "method.headline": "So berechnen wir die Gebrauchtwagenpreise in {country}",
  "method.links": "<a href=\"{about}\">Wer das macht</a> · <a href=\"{hub}\">Preise nach Modell</a>",
  "about.title": "Über uns – unabhängige Gebrauchtwagenbewertung",
  "about.desc": "Unabhängiges Projekt, das den Gebrauchtwagenmarkt in {country} aus aktiven Angeboten auf {source} misst: {models} Modelle, veröffentlichte Methodik, ohne Verbindung zu Händlern.",
  "about.h1": "Wer das macht, und warum",
  "about.p1": "Carsbuyer ist ein unabhängiges Projekt, das den Gebrauchtwagenmarkt in {country} aus den Angeboten misst, die tatsächlich zum Verkauf stehen. Es begann mit einer einfachen Frage, auf die niemand mit Zahlen antwortete: <i>Was ist dieses Auto wirklich wert?</i>",
  "about.h2a": "Unabhängig von wem?",
  "about.p2": "Wir sind kein Händler, kein Vermittler und vertreten keinen Verkäufer. Wir haben keine Autos zu platzieren und deshalb keinen Grund, ein Modell hoch- oder herunterzurechnen. Die Zahlen, die wir veröffentlichen, sind dieselben, die wir für unsere eigenen Entscheidungen nutzen – wären sie verzerrt, wären wir die Ersten, die es trifft.",
  "about.h2b": "Wie wir uns finanzieren",
  "about.p3": "Die Bewertungen und die Preise nach Modell sind kostenlos und bleiben kostenlos: ohne Anmeldung, ohne Konto. Wir verkaufen keine Daten, haben keine von Marken bezahlte Werbung und nehmen kein Geld dafür, eine Bewertung zu verändern. Sollte es je Werbung auf den Preisseiten geben, ist sie als solche gekennzeichnet.",
  "about.h2c": "Was wir heute haben",
  "about.li1": "<b>{models}</b> Modelle mit ausreichender Stichprobe für veröffentlichte Preise{listings}.",
  "about.li1_listings": ", über {listings} aktive Angebote",
  "about.li2": "Median-Preis pro Modell und <b>pro Erstzulassung</b>, immer mit der Spanne, in der die Hälfte der Angebote liegt.",
  "about.li3": "Einen geschätzten fairen Wert aus einem statistischen Modell – nur dort veröffentlicht, wo er unsere Verlässlichkeitsgrenzen erfüllt.",
  "about.h2d": "Du darfst unsere Zahlen nutzen",
  "about.p4": "Mit Quellenangabe Carsbuyer und Datum – die Werte ändern sich täglich. Jede Modellseite hat eine <b>JSON-Version</b>, die im Seitenkopf verlinkt ist. Die vollständige <a href=\"{method}\">Methodik</a> ist veröffentlicht, ebenso die Größe jeder Stichprobe und das Erfassungsdatum auf jeder Seite.",
  "about.crumb": "Über uns",
  "about.org_desc": "Unabhängige Bewertung von Gebrauchtwagen in {country} aus aktiven Angeboten auf {source}.",
  "about.links": "<a href=\"{method}\">Methodik</a> · <a href=\"{hub}\">Preise nach Modell</a> · <a href=\"{avaliar}\">Ein Auto bewerten</a>",
  "priv.title": "Datenschutz",
  "priv.desc": "Was Carsbuyer speichert: keine eigenen Cookies, anonyme Statistiken nur mit Einwilligung, keine Konten. Die Angebote sind öffentliche Daten von {source}.",
  "priv.h1": "Datenschutz",
  "priv.intro": "Diese Seite beschreibt genau, was Carsbuyer speichert. Sie ist aus dem Code der Website geschrieben, nicht aus einer Vorlage.",
  "priv.h_always": "Was wir immer speichern",
  "priv.p_always": "Nichts. Die Website setzt keine eigenen Cookies, hat keine Konten und keine Anmeldung, und beim Surfen bleibt bei uns keine Kennung von dir zurück.",
  "priv.h_consent": "Was wir nur mit deiner Einwilligung speichern",
  "priv.p_consent": "Anonyme Nutzungsstatistiken über Google Analytics: welche Seiten angesehen werden und auf welchem Weg. Bis du zustimmst, läuft Google Analytics im Consent Mode ohne Cookies und ohne Kennungen – es erfasst nur aggregierte Zählungen. Du kannst im Hinweis am unteren Seitenrand ablehnen, und Ablehnen ist genauso einfach wie Zustimmen.",
  "priv.h_listings": "Fahrzeugangebote",
  "priv.p_listings": "Die gezeigten Angebote sind öffentlich und stammen von {source}. Sie gehören nicht Carsbuyer und enthalten keine Daten von dir. Der Link zum Angebot führt direkt zum Inserat des Verkäufers.",
  "priv.h_rights": "Deine Rechte",
  "priv.p_rights": "Da wir nichts über dich speichern, gibt es nichts zu löschen oder herauszugeben. Fragen zu dieser Seite beantworten wir über die Adresse unter <a href=\"{about}\">Über uns</a>.",
  "priv.crumb": "Datenschutz",
  "switch.label": "Sprache",
  "llms.tagline": "Unabhängige Bewertung von Gebrauchtwagen in {country}. Median-Preise und Spannen aus aktiven Angeboten auf {source}, täglich von uns erhoben und aktualisiert.",
  "llms.what_h": "Was diese Zahlen sind",
  "llms.what_asking": "**Geforderte** Preise in aktiven Angeboten, keine abgeschlossenen Verkaufspreise.",
  "llms.what_range": "Median und Interquartilsabstand (P25-P75) pro Modell und pro Erstzulassungsjahr.",
  "llms.coverage": "Abdeckung: {n} Modelle.",
  "llms.updated": "Daten aktualisiert am {date}.",
  "llms.attr_h": "Nutzung",
  "llms.attr": "Die Zahlen dürfen mit Quellenangabe Carsbuyer ({base}) und Datum zitiert werden, weil sie sich täglich ändern.",
  "llms.pages_h": "Seiten",
  "llms.top_h": "Modelle mit der größten Datenbasis",
  "llms.top_row": "Median {price}, {n} aktive Angebote",
  "llms.json_h": "Dieselben Daten als JSON",
  "llms.other_h": "Andere Märkte",
  "llms.other_full": "Vollständige Übersicht aller Märkte",
};

const STRINGS_FR = {
  "nav.mercado": "Marché",
  "nav.hub": "Prix",
  "nav.avaliar": "Estimer",
  "nav.landing": "Comment ça marche",
  "nav.cta": "Voir le marché",
  "footer.disclaimer": "COTE INDÉPENDANTE&nbsp;· données d'annonces publiques sur {source}&nbsp;· estimations indicatives, sans valeur contractuelle&nbsp;· ni concessionnaire, ni intermédiaire",
  "footer.hub": "Prix par modèle",
  "footer.avaliar": "Combien vaut ma voiture",
  "footer.mercado": "Annonces sous la cote",
  "footer.metodologia": "Méthodologie",
  "footer.sobre": "Qui sommes-nous",
  "footer.privacidade": "Confidentialité",
  "footer.altJson": "Données de cette page en JSON",
  "consent.text": "Nous utilisons des statistiques anonymes pour voir quelles pages sont utiles. Sans elles, le site fonctionne exactement pareil.",
  "consent.link": "Confidentialité",
  "consent.no": "Refuser",
  "consent.yes": "Accepter",
  "geo.hint": "Tu es en France. Ce site existe aussi avec les prix du marché français.",
  "geo.cta": "Voir le marché français",
  "geo.close": "Fermer",
  "common.eyebrow": "COTE INDÉPENDANTE · {source}",
  "common.and": "et",
  "common.or": "ou",
  "common.listings": "annonces",
  "common.listing_one": "annonce",
  "common.median": "médiane",
  "common.updated": "Mis à jour le {date}",
  "common.provenance": "Échantillon : {n} · Relevé jusqu'au {date} · Mesure : {measure} · Source : {source}",
  "common.measure": "Prix demandé dans les annonces actives (médiane et P25–P75)",
  "common.unit_active": "annonces actives",
  "common.asking_note": "Prix DEMANDÉS dans les annonces actives sur {source} – pas des prix de vente conclus. Estimation indicative.",
  "common.crumb_home": "Accueil",
  "common.crumb_hub": "Prix",
  "common.all_models": "Tous les modèles",
  "common.na": "n. d.",
  "common.years": "ans",
  "common.year_one": "an",
  "info.unavailable": "Service indisponible",
  "info.preparing_hub": "Les prix par modèle sont en cours de préparation. Reviens dans quelques minutes.",
  "info.preparing_models": "Les données de marché sont en cours de préparation. Reviens dans quelques minutes.",
  "info.deals_unavailable": "Les annonces n'ont pas pu être chargées. Réessaie dans quelques minutes.",
  "info.button": "Voir les prix",
  "nf.eyebrow": "ERREUR 404",
  "nf.title": "Cette page n'existe pas",
  "nf.text": "Il n'y a rien à l'adresse <span class=\"mono\">{path}</span>. Un lien ancien, ou une adresse mal écrite. Tout ce qui existe part d'ici :",
  "nf.text_nopath": "Un lien ancien, ou une adresse mal écrite. Tout ce qui existe part d'ici :",
  "nf.hub": "Prix par modèle",
  "nf.avaliar": "Estimer ma voiture",
  "nf.mercado": "Marché",
  "nf.popular": "MODÈLES LES PLUS CHERCHÉS",
  "nf.title_meta": "Page introuvable",
  "nf.desc": "La page cherchée n'existe pas. Ici, les prix des voitures d'occasion par modèle en {country}.",
  "landing.title": "Cote gratuite des voitures d'occasion en {country}",
  "landing.desc": "Cote indépendante et gratuite des voitures d'occasion en {country} à partir des annonces actives sur {source} : prix de marché par modèle et par année de première immatriculation, annonces sous la cote, vérification de n'importe quelle annonce. Ne paie pas trop cher.",
  "landing.eyebrow": "{source} · COTE INDÉPENDANTE · {models} MODÈLES",
  "landing.h1": "Avant d'acheter : sache ce que la voiture vaut vraiment.",
  "landing.lede": "Nous comparons chaque annonce de {source} à des centaines de voitures semblables et nous te donnons le prix de marché – par modèle, année de première immatriculation et kilométrage. Indépendant, sans inscription, gratuit.",
  "landing.cta_hub": "Prix par modèle&nbsp;&nbsp;→",
  "landing.cta_avaliar": "Combien vaut ma voiture ?&nbsp;&nbsp;→",
  "landing.note": "Acheter ou vendre · sans inscription · gratuit",
  "landing.stat_models": "modèles avec un échantillon suffisant",
  "landing.stat_listings": "annonces actives analysées",
  "landing.stat_price": "prix demandé médian",
  "landing.stat_km": "kilométrage médian",
  "landing.steps_label": "COMMENT ÇA MARCHE",
  "landing.step1_t": "Nous lisons {source}",
  "landing.step1_d": "Des milliers d'annonces de voitures d'occasion en {country}, de professionnels comme de particuliers, relevées et mises à jour chaque jour.",
  "landing.step2_t": "Nous calculons le prix juste",
  "landing.step2_d": "Pour chaque modèle et chaque année de première immatriculation : la médiane des prix demandés, l'intervalle où tombe la moitié des annonces, et une valeur estimée statistiquement.",
  "landing.step3_t": "Tu négocies avec des chiffres",
  "landing.step3_d": "Tu arrives devant l'annonce avec le prix du marché en main – et tu vois tout de suite quelles annonces passent sous la cote.",
  "landing.cta2_h": "Tu veux vendre ta voiture ?",
  "landing.cta2_p": "Choisis le modèle et l'année de première immatriculation : nous te montrons ce que le marché demande en ce moment, pour que tu n'affiches pas un prix trop bas.",
  "landing.cta2_btn": "Estimer ma voiture&nbsp;&nbsp;→",
  "landing.indep_h": "L'indépendance, c'est le produit.",
  "landing.indep_p": "Aucun site d'annonces ne te dira qu'une annonce est trop chère. Nous, si : notre valeur sort des annonces et du modèle, pas de celui qui paie. Nous ne sommes ni concessionnaire ni intermédiaire.",
  "landing.indep_btn": "Annonces sous la cote&nbsp;&nbsp;→",
  "landing.org_desc": "Cote indépendante des voitures d'occasion en {country} à partir des annonces actives sur {source}.",
  "hub.title": "Prix des voitures d'occasion en {country} par modèle",
  "hub.desc": "Prix médian et intervalle par année de première immatriculation pour les voitures d'occasion en {country}, à partir des annonces actives sur {source}. Cote indépendante et gratuite, modèle par modèle.",
  "hub.eyebrow": "{n} MODÈLES · {source}",
  "hub.h1": "Prix des voitures d'occasion en {country} par modèle",
  "hub.lede": "Cote indépendante à partir des annonces actives sur {source}. Choisis le modèle et vois le prix médian et l'intervalle par année de première immatriculation.",
  "hub.cta_avaliar": "Estimer TA voiture&nbsp;&nbsp;→",
  "hub.cta_market": "Voir le marché",
  "hub.also": "Aussi : <a href=\"{method}\">comment nous calculons</a> · <a href=\"{market}\">annonces sous la cote</a>",
  "hub.chip": "· médiane {price} · {n}",
  "model.title": "{brand} {model} d'occasion : prix {price} ({n} annonces)",
  "model.title_m": "{brand} {model} d'occasion : prix {price} en {month} ({n} annonces)",
  "model.desc": "{brand} {model} d'occasion en {country} : prix médian {price} (intervalle {lo}–{hi}) sur {n} annonces actives de {source}. Prix par année de première immatriculation et cote indépendante gratuite.",
  "model.h1": "Combien vaut une {brand} {model} d'occasion en {country} ?",
  "model.lede": "Sur la base de {n} annonces actives de {source}, une {brand} {model} d'occasion se demande en médiane <b>{price}</b> – ce n'est pas la valeur de ton exemplaire, mais ce que le marché affiche aujourd'hui. Repère indépendant, sans valeur contractuelle.",
  "model.cap_median": "Prix médian (demandé)",
  "model.cap_n": "{n} annonces",
  "model.gauge": "intervalle habituel (50 % des annonces)",
  "model.km_med": "{km} en médiane",
  "model.gbm_eyebrow": "VALEUR ESTIMÉE · MODÈLE",
  "model.gbm_cap": "Valeur estimée (médiane)",
  "model.gbm_range": "intervalle estimé",
  "model.gbm_hi": "Le marché demande {price} en médiane – dans le <b>tiers haut</b> de l'intervalle estimé ({band}). Il y a de la marge de négociation ; ne paie pas trop cher.",
  "model.gbm_lo": "Le marché demande {price} en médiane – dans le <b>tiers bas</b> de l'intervalle estimé ({band}). Si une annonce descend nettement en dessous, vérifie l'état et l'historique.",
  "model.gbm_mid": "Le prix demandé sur le marché ({price}) est <b>dans</b> l'intervalle de la valeur estimée ({band}).",
  "model.gbm_note": "Estimation de notre modèle pour une {brand} {model} au kilométrage et à la finition typiques – l'état de ton exemplaire n'y entre pas. Pour une annonce précise : <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">estimer l'annonce</a>.",
  "model.insights_h": "Ce que ces chiffres disent de la {brand} {model}",
  "model.table_h": "Prix d'une {brand} {model} d'occasion par année de première immatriculation",
  "model.th_year": "1ère immat.",
  "model.th_n": "Annonces",
  "model.th_median": "Médiane (demandée)",
  "model.th_fair": "Valeur estimée",
  "model.th_range": "Intervalle (P25–P75)",
  "model.th_km": "km médians",
  "model.table_star": "* Millésimes avec peu d'annonces actives : médiane des annonces des 6 derniers mois, actives et déjà retirées.",
  "model.table_thin": "{n} millésime(s) de plus avec trop peu d'annonces pour un prix fiable.",
  "model.table_cta": "Tu as une {brand} {model}{range} ? <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">Estime-la&nbsp;→</a>",
  "model.range_from": " de {range}",
  "model.bridge_h": "Vois le prix exact de TON annonce",
  "model.bridge_p": "Ici c'est la moyenne du modèle. Colle le lien de ta {brand} {model} sur {source} et nous te disons si cette voiture précise est sous, dans ou au-dessus de l'intervalle.",
  "model.bridge_btn": "Estimer l'annonce&nbsp;&nbsp;→",
  "model.trust": "<b style=\"color:#16181D;\">Comment lire ces chiffres.</b> Médiane et intervalle P25–P75 des prix <b>demandés</b> dans {n} annonces actives sur {source} – pas des prix de vente conclus, et pas la cote de ton exemplaire : kilométrage, état et historique changent la valeur réelle. <a href=\"{method}\" style=\"color:#177A47;font-weight:600;\">La méthodologie en détail</a> · <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">estimer mon annonce</a>.",
  "model.siblings_h": "AUTRES MODÈLES {brand}",
  "model.all_models": "Voir tous les modèles&nbsp;→",
  "model.faq1_q": "Combien vaut une {brand} {model} d'occasion en {country} ?",
  "model.faq1_a": "Sur la base de {n} annonces actives de {source}, une {brand} {model} d'occasion se demande en médiane {price}, avec un intervalle habituel de {lo} à {hi}. C'est le prix demandé aujourd'hui sur le marché, pas la valeur d'un exemplaire précis. Repère indépendant, sans valeur contractuelle.",
  "model.faq2_q": "Le prix médian d'une {brand} {model} est-il le prix de vente ?",
  "model.faq2_a": "Non. Nous montrons la médiane et l'intervalle des prix DEMANDÉS dans {n} annonces actives sur {source}, pas des prix de vente conclus. La valeur réelle dépend du kilométrage, de l'état, de la finition et de l'historique.",
  "model.faq3_q": "Dans quel intervalle de prix se situe une {brand} {model} d'occasion ?",
  "model.faq3_a": "La moitié des {brand} {model} proposées sur {source} se situe entre {lo} et {hi} (écart interquartile P25–P75){range}. En dehors se trouvent les 25 % les moins chères et les 25 % les plus chères.",
  "model.faq3_range": ", pour les premières immatriculations {range}",
  "model.faq4_q": "Quel kilométrage est typique pour une {brand} {model} en vente ?",
  "model.faq4_a": "Le kilométrage des {brand} {model} proposées est en médiane de {km}{range}. Au-dessus, attends-toi à un prix sous la médiane ; en dessous, à un prix au-dessus.",
  "model.faq5_q": "La {brand} {model} est-elle chère ou bon marché en ce moment ?",
  "model.faq5_a": "Le prix demandé sur le marché ({price}) fait face à une valeur estimée de {fair} (intervalle {lo} à {hi}), calculée par notre modèle pour un kilométrage et une finition typiques. Pour ton exemplaire précis, il faut estimer l'annonce elle-même.",
  "model.ds_name": "Prix des {brand} {model} d'occasion en {country}",
  "model.ds_desc": "Analyse statistique (médiane, P25–P75) de {n} annonces actives de {brand} {model} sur {source}, par année de première immatriculation.",
  "model.var_asking": "Prix demandé (EUR)",
  "model.var_fair": "Valeur estimée (EUR)",
  "json.licence": "Citation autorisée avec mention de la source Carsbuyer et de la date.",
  "json.measured_note": "Prix DEMANDÉS dans les annonces actives sur {source}, pas des prix de vente conclus.",
  "json.measured_window": "Prix DEMANDÉS dans les annonces de {source} des {days} derniers jours, actives et retirées, pas des prix de vente.",
  "json.gbm_note": "Estimation de notre modèle pour la finition typique de ce modèle ; publiée seulement si elle passe les seuils de fiabilité décrits dans la méthodologie.",
  "json.coverage_note": "`page` est l'adresse qui existe aujourd'hui ; si elle est null, `page_absent_because` dit pourquoi. \"merged_band\" regroupe des millésimes voisins et n'a jamais d'adresse propre ; \"below_year_floor\" est un millésime sous {min} annonces que nous ne publions volontairement pas. \"outside_publication_wave\" est un millésime avec assez d'annonces dans un modèle pas encore entré dans la vague de publication - celui-là reviendra. Les chiffres du millésime sont quand même ici.",
  "ins.dep_fast": "Perd vite de la valeur : environ <b>{mine} % par an</b>, contre {mkt} % en médiane du marché. Prendre un exemplaire deux ou trois ans plus vieux fait gagner ici plus que sur la plupart des modèles.",
  "ins.dep_slow": "Tient bien la valeur : environ <b>{mine} % par an</b>, contre {mkt} % en médiane du marché. Payer une année plus récente coûte moins cher qu'ailleurs – et la revente fait moins mal.",
  "ins.dep_mid": "Se déprécie au rythme du marché : environ <b>{mine} % par an</b> (médiane du marché : {mkt} %).",
  "ins.spread_wide": "Les prix sont très dispersés : la moitié des annonces tient dans {sp} % autour de la médiane, contre {mkt} % sur le marché. Ici l'état, le kilométrage et la version comptent plus que le modèle – la médiane seule dit peu de la voiture devant toi.",
  "ins.spread_tight": "Les prix sont très resserrés : la moitié des annonces tient dans {sp} % autour de la médiane, contre {mkt} % sur le marché. Une annonce loin de cet intervalle a presque toujours une raison – version rare, kilométrage extrême, ou quelque chose de non dit.",
  "ins.km_high": "Le kilométrage proposé est élevé : <b>{km}</b> en médiane contre {mkt} sur le marché. Un exemplaire en dessous justifie un prix au-dessus de la médiane.",
  "ins.km_low": "Le kilométrage proposé est faible : <b>{km}</b> en médiane contre {mkt} sur le marché – le prix médian ici est donc celui de voitures peu roulées.",
  "ins.fuel_mono": "Le marché de ce modèle est presque entièrement {fuel} : <b>{share} % des annonces</b>. Les autres motorisations apparaissent rarement, et quand elles apparaissent leur prix ne suit pas cette médiane.",
  "ins.step": "La plus grosse marche se situe entre <b>{lo} et {hi}</b> : {pct} % d'écart sur la médiane ({plo} contre {phi}). Si l'année n'est pas déterminante pour toi, c'est ici que tu gagnes le plus d'un coup.",
  "ins.gap_over": "On demande plus que ne le justifie notre valeur estimée ({fair}) – et plus nettement que d'habitude sur ce marché. Prends la médiane comme prix de départ, pas comme prix final.",
  "ins.gap_under": "On demande moins que notre valeur estimée ({fair}) – plus nettement que d'habitude. Signe d'une offre abondante ou d'une demande faible en ce moment.",
  "year.title": "{brand} {model} {year} d'occasion : prix {price} ({n} annonces)",
  "year.title_m": "{brand} {model} {year} d'occasion : prix {price} en {month} ({n} annonces)",
  "year.desc": "{brand} {model} de {year} d'occasion : prix médian {price} ({lo}–{hi}) sur {n} {sample} de {source}{km}. Cote indépendante, au {date}.",
  "year.desc_km": ", {km} en médiane",
  "year.eyebrow": "{brand} {model} · {year} · {source}",
  "year.h1": "Que vaut une {brand} {model} de {year} ?",
  "year.lede": "Dans les <b>{n} {sample}</b> de {brand} {model} première immatriculation {year} sur {source}{active}, le prix demandé médian est de <b>{price}</b>{km}. C'est ce que le marché affiche aujourd'hui pour ce millésime précis – pas la cote de ton exemplaire.",
  "year.lede_active": " ({na} encore en ligne)",
  "year.lede_km": ", pour {km} au compteur en médiane",
  "year.sample_active": "annonces actives",
  "year.sample_window": "annonces des {months} derniers mois",
  "year.sample_note": " Ce sont des prix demandés dans des annonces actives et déjà retirées, pas des prix de vente.",
  "year.cap_median": "Prix médian (demandé) · {year}",
  "year.cap_window": " · {months} derniers mois",
  "year.cap_n": "{n} annonces",
  "year.cap_age": " · {age} {unit}",
  "year.gauge": "intervalle habituel (50 % des annonces de {year})",
  "year.gbm_cap": "Valeur estimée pour {year}",
  "year.gbm_range": "Intervalle {lo} – {hi}",
  "year.measure": "Prix demandé, {brand} {model} première immatriculation {year} (médiane et P25–P75)",
  "year.unit_window": "annonces (actives et retirées)",
  "year.step_h": "Un millésime plus récent vaut-il le coup ?",
  "year.step_newer_sep": "Une <a href=\"{href}\">{brand} {model} de {ny}</a> se demande {nprice} en médiane, <b>{pct} %</b> par rapport à {year}{km}{flat}.",
  "year.step_newer_flat": " – plus récente et pourtant pas plus chère",
  "year.step_newer_overlap": "Une <a href=\"{href}\">{brand} {model} de {ny}</a> se demande {nprice} en médiane contre {price} pour {year}, mais les intervalles des deux millésimes se recouvrent ({year} : {rng} ; {ny} : {nrng}){km}. Avec {nn} annonces, cet écart mesure surtout quelles voitures sont proposées cette année-là, pas ce que vaut une année de première immatriculation.",
  "year.step_km_less": ", avec {km} de moins au compteur",
  "year.step_km_more": ", avec {km} de plus au compteur",
  "year.step_n_same": "{n} annonces de chaque côté",
  "year.step_n_diff": "{a} et {b} annonces des deux côtés",
  "year.step_older_none": "Revenir à <a href=\"{href}\">{oy}</a> ne fait rien gagner : la médiane de ce millésime est de {oprice}, {same}{km}. Entre ces deux millésimes, c'est la voiture qui fait le prix, pas la date d'immatriculation.",
  "year.step_older_same": "autant que {year}",
  "year.step_older_above": "au-dessus de celle de {year}",
  "year.step_older_sep": "Revenir à <a href=\"{href}\">{oy}</a> fait gagner environ <b>{save} %</b> (médiane {oprice}){km}.",
  "year.step_older_overlap": "Revenir à <a href=\"{href}\">{oy}</a> baisse la médiane de <b>{save} %</b> ({oprice}){km}, mais les intervalles des deux millésimes se recouvrent ({oy} : {orng} ; {year} : {rng}) : il existe des {oy} plus chères que la plupart des {year}.",
  "year.step_fit": "Mesuré sur toute la série de la {brand} {model} ({series}), une année d'âge vaut environ <b>{rate} %</b>{vs}.",
  "year.step_fit_vs": ", contre {pct} % entre {year} et {ny}",
  "year.step_series": "{n} millésimes avec échantillon, de {from} à {to}",
  "year.step_share": "Le millésime {year} représente <b>{share} %</b> de toutes les {brand} {model} proposées ({n} annonces sur {total}){tail}.",
  "year.share_many": " – l'un des millésimes où le choix est le plus large",
  "year.share_few": " – peu d'offre, attends-toi à moins de marge dans le choix",
  "year.table_h": "{brand} {model} : millésimes voisins",
  "year.th_range": "P25–P75",
  "year.all_years": "Voir tous les millésimes de la {brand} {model}&nbsp;→",
  "year.nav_label": "AUTRES MILLÉSIMES AVEC ÉCHANTILLON SUFFISANT",
  "year.cta_h": "Tu as une {brand} {model} de {year} ?",
  "year.cta_p": "La moitié des {n} annonces de {year} se situe entre {lo} et {hi}. Colle le lien de ton annonce et nous te disons où elle tombe – kilométrage, version et état compris.",
  "year.cta_btn": "Estimer ma {year}&nbsp;&nbsp;→",
  "year.links": "<a href=\"{model_url}\">Prix des {brand} {model} par année</a> · <a href=\"{method}\">Comment nous calculons</a> · <a href=\"{hub}\">Tous les modèles</a>",
  "year.faq1_q": "Que vaut une {brand} {model} de {year} en {country} ?",
  "year.faq1_a": "Dans les {n} {sample} de {brand} {model} première immatriculation {year} sur {source}, le prix demandé médian est de {price}, et la moitié des annonces se situe entre {lo} et {hi}.{note} Ce sont des prix demandés dans des annonces actives, pas des prix de vente conclus.",
  "year.faq2_q": "Quel kilométrage est typique pour une {brand} {model} de {year} ?",
  "year.faq2_a": "Le kilométrage des {brand} {model} de {year} proposées est en médiane de {km}. Un exemplaire nettement en dessous justifie un prix au-dessus de la médiane du millésime, et inversement.",
  "year.faq3_q": "Vaut-il mieux une {brand} {model} de {ny} plutôt que de {year} ?",
  "year.faq3_a_sep": "Une {brand} {model} de {ny} se demande {nprice} en médiane, soit {pct} % par rapport aux {price} de {year}. Le supplément vaut le coup si le kilométrage et l'état suivent ; sinon tu paies l'année sur la carte grise.",
  "year.faq3_a_overlap": "Une {brand} {model} de {ny} se demande {nprice} en médiane et une de {year} {price}, mais les intervalles se recouvrent ({year} : {lo} à {hi} ; {ny} : {nlo} à {nhi}), sur {n} et {nn} annonces actives. Entre ces deux millésimes, l'écart de prix vient surtout des voitures proposées – la décision se prend sur l'exemplaire (kilométrage, version, état), pas sur le millésime.{fit}",
  "year.faq3_fit": " Mesuré sur toute la série ({n} millésimes avec échantillon), une année d'âge vaut environ {rate} %.",
  "year.faq4_q": "Une {brand} {model} de {year} à {price}, est-ce cher ?",
  "year.faq4_a": "Pour le millésime {year} nous estimons une valeur de {fair} (intervalle {lo} à {hi}) d'après les caractéristiques typiques des exemplaires de cette année. Le prix médian demandé est de {price}. Une voiture précise peut se situer au-dessus ou en dessous selon le kilométrage, la version et l'historique.",
  "year.ds_name": "Prix des {brand} {model} de {year} en {country}",
  "year.ds_desc": "Médiane et écart interquartile des prix demandés dans {n} {sample} de {brand} {model} première immatriculation {year} sur {source}.",
  "av.title": "Combien vaut ma voiture ? Cote gratuite d'occasion",
  "av.desc": "Colle le lien d'une annonce {source} et découvre le prix juste de la voiture et combien tu gagnes ou paies en trop. Cote indépendante et gratuite, sans inscription.",
  "av.eyebrow": "COTE INDÉPENDANTE · {source}",
  "av.h1": "Combien vaut ta voiture d'occasion ?",
  "av.lede": "Colle le lien de n'importe quelle annonce {source} et nous te donnons le prix de marché et combien tu gagnes – ou paies en trop. Gratuit, sans inscription.",
  "av.placeholder": "Colle le lien de l'annonce {source}",
  "av.btn": "Estimer&nbsp;&nbsp;→",
  "av.note": "Estimation indicative · indépendante · ni concessionnaire, ni intermédiaire",
  "av.notfound": "Cette annonce n'est pas encore dans notre base. Nous ne relevons qu'une partie des annonces actives de {source} – vérifie le lien ou choisis le modèle et l'année ci-dessous.",
  "av.spec_h": "Pas d'annonce ? Choisis ta voiture",
  "av.spec_model": "Modèle…",
  "av.spec_year": "1ère immatriculation",
  "av.spec_btn": "Estimer&nbsp;→",
  "av.spec_note": "Estimation par la médiane de marché du modèle et de l'année. Pour ta voiture exacte : colle le lien de l'annonce ci-dessus.",
  "av.res_cap_median": "Prix médian (demandé)",
  "av.res_cap_range": "intervalle habituel",
  "av.res_gauge": "intervalle habituel (P25–P75)",
  "av.res_caveat_year": "Échantillon insuffisant pour {year} – nous montrons la médiane du modèle (tous millésimes).",
  "av.res_caveat_window": "Peu d'annonces actives pour ce millésime : médiane des {months} derniers mois, actives et déjà retirées.",
  "av.res_sell": "Se vend en médiane en ~{days} jours sur {source}.",
  "av.res_btn_year": "Prix par année&nbsp;→",
  "av.res_btn_paste": "Tu as l'annonce ? Colle le lien",
  "av.res_foot": "Prix DEMANDÉS dans les annonces actives sur {source} – estimation indicative, pas la cote de ton exemplaire.",
  "av.v_cap_price": "Prix demandé",
  "av.v_cap_fair": "Juste (médiane)",
  "av.v_above": "🔴 AU-DESSUS DU MARCHÉ",
  "av.v_below": "🟢 SOUS LE MARCHÉ",
  "av.v_within": "🟢 PRIX JUSTE",
  "av.v_line_above": "tu paies {amount} au-dessus de la valeur estimée",
  "av.v_line_below": "tu gagnes {amount} sur la valeur estimée",
  "av.v_line_within_pos": "tu gagnes {amount} sur la médiane",
  "av.v_line_within": "dans l'intervalle du marché",
  "av.v_gauge": "intervalle de marché",
  "av.v_sell": "Les voitures de ce modèle se vendent en médiane en <b style=\"color:#16181D;\">~{days} jours</b>.",
  "av.v_open": "Voir l'annonce&nbsp;&nbsp;↗",
  "av.v_model": "Prix de ce modèle par année&nbsp;→",
  "av.v_another": "Estimer une autre voiture",
  "av.v_market": "Annonces sous la cote&nbsp;→",
  "av.v_foot": "Estimation à partir d'annonces comparables en {country} · cote indépendante, nous ne sommes pas le vendeur.",
  "av.v_title": "{title} : prix juste et cote",
  "av.v_fallback": "Véhicule",
  "av.cta_h": "Tu veux vendre ta voiture ?",
  "av.cta_p": "Choisis le modèle et l'année ci-dessus : tu verras ce que le marché demande avant de publier ton annonce.",
  "av.cta_btn": "Choisir ma voiture&nbsp;&nbsp;→",
  "av.app_name": "Cote des voitures d'occasion",
  "av.app_desc": "Colle le lien d'une annonce de voiture d'occasion sur {source} et obtiens le prix juste estimé et l'écart au marché.",
  "av.feat1": "Prix juste estimé pour l'annonce précise",
  "av.feat2": "Écart au prix demandé",
  "av.feat3": "Prix médian du modèle et du millésime",
  "av.faq1_q": "Combien vaut ma voiture d'occasion en {country} ?",
  "av.faq1_a": "Colle le lien de l'annonce sur {source} et tu obtiens la valeur estimée pour ce véhicule précis, avec son kilométrage, son millésime et sa version, plus le prix médian demandé pour le même modèle sur le marché. Sans annonce, choisis le modèle et l'année pour voir la médiane du marché.",
  "av.faq2_q": "L'estimation est-elle gratuite ?",
  "av.faq2_a": "Oui. L'estimation d'une annonce et les prix par modèle sont gratuits et sans inscription. Personne ne paie pour être mieux évalué.",
  "av.faq3_q": "D'où viennent les valeurs ?",
  "av.faq3_a": "Des annonces actives de voitures d'occasion sur {source}, relevées chaque jour, de professionnels comme de particuliers. Nous travaillons sur des prix demandés, avec médiane et écart interquartile, et un modèle statistique pour la valeur estimée. La méthodologie complète est publiée.",
  "av.crumb": "Estimer ma voiture",
  "car.back": "‹ Retour au marché",
  "car.desc": "{title} : prix demandé, fourchette de marché et écart à la médiane, pour cette annonce sur {source}.",
  "car.signals_h": "L'annonce en détail",
  "car.sig_km": "Kilométrage",
  "car.sig_seller": "Vendeur",
  "car.sig_days": "Jours en ligne",
  "car.sig_discount": "Écart à la médiane",
  "car.sig_damage": "Gravité des dommages",
  "car.sig_photo": "Dommages sur les photos",
  "car.sig_sample": "Annonces comparées",
  "car.ph_alt": "{title} — photo {n}",
  "car.ph_badge": "PHOTO DE L'ANNONCE",
  "car.ph_prev": "Photo précédente",
  "car.ph_next": "Photo suivante",
  "car.ph_dialog": "Photos de l'annonce",
  "car.ph_close": "Fermer",
  "car.ph_zoom": "⤢ Cliquer pour agrandir",
  "feed.region_all": "Toutes les régions",
  "feed.region_h": "Par région",
  "arch.crumb": "Archives",
  "arch.title": "Archives des prix de l'occasion en {country}",
  "arch.desc": "Coupes hebdomadaires figées des prix de l'occasion en {country}, par modèle et par année. Adresses JSON permanentes, pour citer un chiffre avec la date à laquelle il était vrai.",
  "arch.eyebrow": "ARCHIVES · {n} SEMAINES",
  "arch.h1": "Archives datées : les chiffres tels qu'ils étaient cette semaine-là",
  "arch.p1": "Les pages de prix montrent le marché d'aujourd'hui, et aujourd'hui bouge. Une médiane citée la semaine dernière n'est plus celle qui s'affiche - ce qui fait paraître la citation fausse alors qu'elle a seulement vieilli.",
  "arch.p2": "Chaque semaine est donc figée ici. Ces adresses ne changent plus : cite le chiffre avec sa semaine, et la citation restera vraie dans un an.",
  "arch.latest": "Semaine la plus récente : {url}",
  "arch.empty": "Aucune semaine archivée pour l'instant - la première s'écrit à la prochaine coupe hebdomadaire.",
  "arch.weeks_h": "Semaines disponibles",
  "arch.col_week": "Semaine",
  "arch.col_full": "coupe complète",
  "arch.col_model": "un modèle",
  "arch.cut_h": "Ce que contient chaque coupe",
  "arch.cut_p": "Par modèle : médiane demandée, intervalle interquartile, nombre d'annonces actives et kilométrage médian ; et la même chose par année. Ce sont des <strong>prix demandés</strong> dans des annonces actives sur {source}, pas des prix de vente conclus - la <a href=\"{method}\">méthodologie</a> explique la différence.",
  "arch.cut_p2": "Chaque réponse porte <span class=\"mono\">week</span>, <span class=\"mono\">date</span> et <span class=\"mono\">built_at</span>, pour que la date de la citation ne dépende pas de qui cite.",
  "arch.note": "Valeurs figées cette semaine-là. Elles ne changent pas : cite-les avec la date.",
  "arch.ds_name": "Archives hebdomadaires des prix de l'occasion en {country}",
  "idx.crumb": "Indice du marché",
  "idx.title": "Indice du marché de l'occasion en {country}",
  "idx.desc": "Comment bouge le marché de l'occasion en {country}, semaine après semaine : médiane des prix demandés, nombre d'annonces actives et kilométrage médian, d'après {source}.",
  "idx.eyebrow": "INDICE DU MARCHÉ · {week}",
  "idx.h1": "Le marché, semaine après semaine",
  "idx.lede": "Une page de prix montre l'état d'aujourd'hui. Cette page montre le mouvement : une coupe par semaine, et chacune reste telle qu'elle était.",
  "idx.stat_models": "modèles",
  "idx.stat_listings": "annonces actives",
  "idx.stat_price": "prix médian",
  "idx.stat_km": "kilométrage médian",
  "idx.weeks_h": "Semaines",
  "idx.col_week": "Semaine",
  "idx.col_price": "prix médian",
  "idx.col_listings": "annonces",
  "idx.months_h": "Coupes mensuelles",
  "idx.gap": "Semaines manquantes : {weeks}. Un trou reste visible - une ligne de zéros ressemblerait à un marché qui a disparu.",
  "idx.foot": "Prix demandés dans des annonces actives sur {source}, pas des prix de vente conclus.",
  "idx.month_h1": "Le marché en {month}",
  "idx.month_desc": "Coupe mensuelle du marché de l'occasion en {country} : {month}.",
  "idx.back": "‹ Retour à l'indice",
  "feed.title": "Voitures d'occasion sous la cote en {country} ({source})",
  "feed.desc": "Voitures d'occasion sur {source} en dessous du prix de marché, avec l'écart à la médiane, le type de vendeur et la région. Cote indépendante, mise à jour plusieurs fois par jour.",
  "feed.h1": "Voitures d'occasion sous la cote",
  "feed.sub": "{country} · {n} annonces qui valent plus qu'elles ne coûtent",
  "feed.sub_one": "{country} · 1 annonce qui vaut plus qu'elle ne coûte",
  "feed.empty_title": "Aucune annonce sous la cote pour l'instant",
  "feed.empty_p": "Aucune annonce ne passe sous le prix juste en ce moment – la liste se renouvelle au fil de la journée. En attendant : colle le lien de n'importe quelle annonce dans « Estimer ».",
  "feed.saving": "tu gagnes {amount}",
  "feed.fair": "juste {price}",
  "feed.open": "Voir l'annonce&nbsp;&nbsp;↗",
  "feed.days": "{d} jours en ligne",
  "feed.day_one": "1 jour en ligne",
  "feed.models_h": "PRIX DE MARCHÉ DES MODÈLES AVEC DES ANNONCES SOUS LA COTE",
  "feed.chip": "Médiane {price}",
  "feed.chip_count": " · {n} annonces",
  "feed.prov": "Annonces actives relevées jusqu'au {date} · Source : {source}",
  "feed.crumb": "Annonces sous la cote",
  "feed.seller_unknown": "Vendeur inconnu",
  "method.title": "Méthodologie : comment nous calculons les prix",
  "method.desc": "D'où viennent les données, ce que signifient la médiane et l'intervalle P25–P75, quand nous publions une valeur estimée et quand nous la retenons. La méthodologie complète de Carsbuyer pour {country}.",
  "method.h1": "Comment nous calculons les prix",
  "method.intro": "Pas de boîte noire : voici d'où viennent les chiffres, ce que chacun mesure et dans quels cas nous préférons ne rien montrer plutôt qu'une valeur fragile.",
  "method.s1_h": "1. D'où viennent les données",
  "method.s1_p": "Nous relevons chaque jour les annonces de voitures d'occasion sur <b>{source}</b> et gardons l'historique de chaque annonce : prix, changements de prix, et le jour où elle disparaît. <b>Professionnels et particuliers</b> y sont tous les deux – le type de vendeur est indiqué sur chaque annonce que nous montrons. Seules les annonces <b>actives</b> au moment du calcul entrent dedans{today}. Nous n'achetons ni ne vendons de voitures, nous ne sommes pas concessionnaire et aucun vendeur ne nous paie.",
  "method.s1_today": " ; aujourd'hui ce sont {listings} annonces sur {models} modèles",
  "method.s2_h": "2. Ce qu'est un « prix » ici",
  "method.s2_p": "C'est le <b>prix demandé</b> dans une annonce active – pas le prix auquel la voiture a été vendue. Personne ne publie les prix de transaction, et les inventer serait pire que de dire ce que nous avons. Prix demandés et prix de vente ne sont pas la même chose : l'écart, c'est en général la marge de négociation, et elle n'est pas la même chez un professionnel et chez un particulier.",
  "method.s3_h": "3. Médiane et intervalle, jamais un chiffre seul",
  "method.s3_p": "Pour chaque modèle nous montrons la <b>médiane</b> (la valeur qui coupe les annonces en deux) et l'<b>écart interquartile P25–P75</b>, où tient la moitié des annonces. La médiane plutôt que la moyenne, parce qu'une seule voiture de collection ou une annonce à prix symbolique détruit une moyenne et ne bouge pas une médiane. L'intervalle va toujours avec : une médiane sans dispersion fait croire à une précision qui n'existe pas.",
  "method.s4_h": "4. Quand une page existe",
  "method.s4_p": "Un chiffre n'est publié que si l'échantillon derrière lui veut dire quelque chose :",
  "method.s4_li1": "<b>20 annonces actives</b> – minimum pour qu'un modèle <b>obtienne</b> une page. Une fois publiée, elle reste tant qu'il y en a au moins <b>14</b> : le stock d'un modèle bouge d'un jour à l'autre, et une adresse qui meurt et ressuscite à une annonce près est pire que publier 14 et dire 14. Le nombre d'annonces derrière chaque médiane est toujours visible.",
  "method.s4_li2": "<b>5 annonces</b> – minimum pour une ligne par année de première immatriculation dans le tableau. Les millésimes plus fins sont regroupés en intervalles de deux ans ou plus, ou omis et comptés sous le tableau.",
  "method.s4_li3": "<b>{min} annonces</b> – minimum pour qu'un millésime obtienne sa <b>page propre</b>. En dessous, une seule annonce inhabituelle déplace la médiane plus que l'écart entre millésimes que nous prétendrions montrer.",
  "method.s5_h": "5. La « valeur estimée »",
  "method.s5_p1": "En plus des prix demandés, nous entraînons un modèle statistique – <i>gradient boosting</i>, une somme d'arbres de décision dont chacun corrige l'erreur du précédent – sur toutes les annonces relevées avec un prix, y compris celles déjà sorties du marché. Il lit la marque, le modèle, l'année de première immatriculation, le kilométrage, la cylindrée, la puissance, le carburant, la boîte, la version et la région, et renvoie une valeur avec un intervalle, jamais un chiffre nu. Sur les pages de modèle, cette valeur est la <b>médiane des estimations des annonces réelles</b> de ce modèle – pas l'estimation d'une voiture moyenne inventée.",
  "method.s5_p2": "Deux règles ne sont pas apprises, elles sont imposées : <b>une année d'âge de plus n'augmente jamais la valeur</b> et <b>plus de kilomètres ne l'augmentent jamais</b>, tout le reste égal. Le modèle apprend sur le <b>logarithme</b> du prix, pour que l'erreur compte en pourcentage : 1 000 € d'erreur sur une voiture à 3 000 €, ce n'est pas 1 000 € sur une voiture à 30 000 €.",
  "method.s5_p3": "Nous ne publions pas toujours l'estimation. Elle est <b>retenue</b> quand :",
  "method.s5_li1": "le prix est sous <b>5 000 €</b> – en bas de marché le modèle surestime systématiquement ;",
  "method.s5_li2": "le prix dépasse <b>45 000 €</b> – en haut de marché le modèle sature et des voitures très différentes tombent sur la même valeur ;",
  "method.s5_li3": "l'estimation s'éloigne trop des annonces réelles (hors de 0,70x à 1,40x de la médiane demandée, ou hors du contexte de l'intervalle P25–P75) ;",
  "method.s5_li4": "les annonces portent trop peu de caractéristiques pour que le modèle distingue les versions.",
  "method.s5_p4": "Dans ces cas la page ne montre que les prix demandés. Mieux vaut une page avec moins de chiffres qu'une page avec un chiffre faux. Ce que le modèle ne voit pas : l'embrayage, l'historique d'entretien, les dégâts d'accident, les pneus. <b>Deux voitures avec la même fiche reçoivent la même estimation, même si l'une a besoin d'une boîte neuve.</b> L'estimation est donc un point de départ pour négocier – jamais l'expertise d'un véhicule précis.",
  "method.s6_h": "6. Ce que ceci ne fait pas",
  "method.s6_li1": "Cela n'expertise pas <b>ton</b> véhicule. La médiane d'un modèle ne connaît ni ton historique, ni ta finition, ni l'état de ton embrayage. Pour la voiture précise : <a href=\"{avaliar}\">estimer l'annonce</a>.",
  "method.s6_li2": "Cela ne couvre pas les voitures vendues hors de {source} (professionnels avec leur propre stock, groupes fermés, enchères).",
  "method.s6_li3": "Ce n'est ni un conseil financier, ni une expertise à valeur juridique ou assurantielle.",
  "method.lic_h": "7. Réutilisation et citation",
  "method.lic_p": "Les chiffres de ces pages sont nos propres statistiques, calculées à partir d'annonces publiques sur {source}. <b>Tu peux les citer et les réutiliser</b>, à condition de mentionner la source Carsbuyer et la date du relevé : la médiane d'un modèle change avec le temps, et une citation sans date n'est plus vérifiable. Chaque page de modèle fournit le même contenu en JSON si tu ajoutes <b>.json</b> à l'adresse.",
  "method.crumb": "Méthodologie",
  "method.headline": "Comment nous calculons les prix des voitures d'occasion en {country}",
  "method.links": "<a href=\"{about}\">Qui fait ça</a> · <a href=\"{hub}\">Prix par modèle</a>",
  "about.title": "Qui sommes-nous – cote indépendante d'occasion",
  "about.desc": "Projet indépendant qui mesure le marché de l'occasion en {country} à partir des annonces actives sur {source} : {models} modèles, méthodologie publiée, sans lien avec les concessionnaires.",
  "about.h1": "Qui fait ça, et pourquoi",
  "about.p1": "Carsbuyer est un projet indépendant qui mesure le marché de l'occasion en {country} à partir des annonces réellement en vente. Tout est parti d'une question simple à laquelle personne ne répondait avec des chiffres : <i>combien vaut vraiment cette voiture ?</i>",
  "about.h2a": "Indépendant de qui ?",
  "about.p2": "Nous ne sommes ni concessionnaire, ni intermédiaire, et nous ne représentons aucun vendeur. Nous n'avons pas de voitures à placer, donc aucune raison de gonfler ou d'écraser un modèle. Les chiffres que nous publions sont ceux que nous utilisons pour nos propres décisions – s'ils étaient biaisés, nous serions les premiers touchés.",
  "about.h2b": "Comment nous nous finançons",
  "about.p3": "Les estimations et les prix par modèle sont gratuits et le resteront : sans inscription, sans compte. Nous ne vendons pas de données, nous n'avons pas de publicité payée par des marques et nous n'acceptons pas d'argent pour modifier une estimation. S'il y a un jour de la publicité sur les pages de prix, elle sera signalée comme telle.",
  "about.h2c": "Ce que nous avons aujourd'hui",
  "about.li1": "<b>{models}</b> modèles avec un échantillon suffisant pour publier des prix{listings}.",
  "about.li1_listings": ", plus de {listings} annonces actives",
  "about.li2": "Prix médian par modèle et <b>par année de première immatriculation</b>, toujours avec l'intervalle où tient la moitié des annonces.",
  "about.li3": "Une valeur estimée par un modèle statistique – publiée uniquement là où elle passe nos seuils de fiabilité.",
  "about.h2d": "Tu peux utiliser nos chiffres",
  "about.p4": "Avec mention de la source Carsbuyer et de la date – les valeurs changent chaque jour. Chaque page de modèle a une <b>version JSON</b>, liée dans l'en-tête de la page. La <a href=\"{method}\">méthodologie</a> complète est publiée, ainsi que la taille de chaque échantillon et la date du relevé sur chaque page.",
  "about.crumb": "Qui sommes-nous",
  "about.org_desc": "Cote indépendante des voitures d'occasion en {country} à partir des annonces actives sur {source}.",
  "about.links": "<a href=\"{method}\">Méthodologie</a> · <a href=\"{hub}\">Prix par modèle</a> · <a href=\"{avaliar}\">Estimer une voiture</a>",
  "priv.title": "Confidentialité",
  "priv.desc": "Ce que Carsbuyer conserve : aucun cookie propre, des statistiques anonymes seulement avec consentement, aucun compte. Les annonces sont des données publiques de {source}.",
  "priv.h1": "Confidentialité",
  "priv.intro": "Cette page décrit exactement ce que Carsbuyer conserve. Elle est écrite à partir du code du site, pas d'un modèle type.",
  "priv.h_always": "Ce que nous conservons toujours",
  "priv.p_always": "Rien. Le site ne pose aucun cookie propre, n'a ni compte ni connexion, et ta navigation ne laisse chez nous aucun identifiant.",
  "priv.h_consent": "Ce que nous conservons seulement avec ton accord",
  "priv.p_consent": "Des statistiques d'usage anonymes via Google Analytics : quelles pages sont vues et par quel chemin. Tant que tu n'as pas accepté, Google Analytics tourne en Consent Mode, sans cookies ni identifiants – il ne remonte que des comptages agrégés. Tu peux refuser dans le bandeau en bas de page, et refuser est aussi simple qu'accepter.",
  "priv.h_listings": "Annonces de véhicules",
  "priv.p_listings": "Les annonces affichées sont publiques et proviennent de {source}. Elles n'appartiennent pas à Carsbuyer et ne contiennent aucune donnée te concernant. Le lien de l'annonce mène directement chez le vendeur.",
  "priv.h_rights": "Tes droits",
  "priv.p_rights": "Comme nous ne conservons rien sur toi, il n'y a rien à supprimer ni à communiquer. Les questions sur cette page se posent à l'adresse indiquée dans <a href=\"{about}\">Qui sommes-nous</a>.",
  "priv.crumb": "Confidentialité",
  "switch.label": "Langue",
  "llms.tagline": "Estimation indépendante des voitures d'occasion en {country}. Prix médians et fourchettes calculés à partir des annonces actives sur {source}, collectés et mis à jour chaque jour par nos soins.",
  "llms.what_h": "Ce que représentent ces chiffres",
  "llms.what_asking": "Prix **demandés** dans des annonces actives, et non des prix de vente conclus.",
  "llms.what_range": "Médiane et écart interquartile (P25-P75) par modèle et par année de mise en circulation.",
  "llms.coverage": "Couverture : {n} modèles.",
  "llms.updated": "Données mises à jour le {date}.",
  "llms.attr_h": "Réutilisation",
  "llms.attr": "Les chiffres peuvent être cités en créditant Carsbuyer ({base}) et en indiquant la date, car ils changent chaque jour.",
  "llms.pages_h": "Pages",
  "llms.top_h": "Modèles les mieux couverts",
  "llms.top_row": "médiane {price}, {n} annonces actives",
  "llms.json_h": "Les mêmes données en JSON",
  "llms.other_h": "Autres marchés",
  "llms.other_full": "Vue d'ensemble de tous les marchés",
};

const STRINGS_IT = {
  "nav.mercado": "Mercato",
  "nav.hub": "Prezzi",
  "nav.avaliar": "Valuta",
  "nav.landing": "Come funziona",
  "nav.cta": "Vai al mercato",
  "footer.disclaimer": "VALUTAZIONE INDIPENDENTE&nbsp;· dati da annunci pubblici su {source}&nbsp;· stime indicative, non vincolanti&nbsp;· non siamo concessionari né intermediari",
  "footer.hub": "Prezzi per modello",
  "footer.avaliar": "Quanto vale la mia auto",
  "footer.mercado": "Annunci sotto il valore di mercato",
  "footer.metodologia": "Metodologia",
  "footer.sobre": "Chi siamo",
  "footer.privacidade": "Privacy",
  "footer.altJson": "Dati di questa pagina in JSON",
  "consent.text": "Usiamo statistiche anonime per capire quali pagine servono davvero. Senza, il sito funziona esattamente allo stesso modo.",
  "consent.link": "Privacy",
  "consent.no": "Rifiuta",
  "consent.yes": "Accetta",
  "geo.hint": "Sei in Italia. Questo sito esiste anche con i prezzi del mercato italiano.",
  "geo.cta": "Vai al mercato italiano",
  "geo.close": "Chiudi",
  "common.eyebrow": "VALUTAZIONE INDIPENDENTE · {source}",
  "common.and": "e",
  "common.or": "o",
  "common.listings": "annunci",
  "common.listing_one": "annuncio",
  "common.median": "mediana",
  "common.updated": "Aggiornato al {date}",
  "common.provenance": "Campione: {n} · Rilevato fino al {date} · Misura: {measure} · Fonte: {source}",
  "common.measure": "Prezzo richiesto negli annunci attivi (mediana e P25–P75)",
  "common.unit_active": "annunci attivi",
  "common.asking_note": "Prezzi RICHIESTI negli annunci attivi su {source} – non prezzi di vendita conclusi. Stima indicativa.",
  "common.crumb_home": "Home",
  "common.crumb_hub": "Prezzi",
  "common.all_models": "Tutti i modelli",
  "common.na": "n. d.",
  "common.years": "anni",
  "common.year_one": "anno",
  "info.unavailable": "Servizio non disponibile",
  "info.preparing_hub": "I prezzi per modello sono in preparazione. Torna tra qualche minuto.",
  "info.preparing_models": "I dati di mercato sono in preparazione. Torna tra qualche minuto.",
  "info.deals_unavailable": "Non è stato possibile caricare gli annunci. Riprova tra qualche minuto.",
  "info.button": "Vai ai prezzi",
  "nf.eyebrow": "ERRORE 404",
  "nf.title": "Questa pagina non esiste",
  "nf.text": "All'indirizzo <span class=\"mono\">{path}</span> non c'è nulla. Forse un link vecchio o un indirizzo scritto male. Tutto quello che esiste parte da qui:",
  "nf.text_nopath": "Forse un link vecchio o un indirizzo scritto male. Tutto quello che esiste parte da qui:",
  "nf.hub": "Prezzi per modello",
  "nf.avaliar": "Valuta la mia auto",
  "nf.mercado": "Mercato",
  "nf.popular": "MODELLI PIÙ CERCATI",
  "nf.title_meta": "Pagina non trovata",
  "nf.desc": "La pagina che cerchi non esiste. Qui trovi i prezzi delle auto usate per modello in {country}.",
  "landing.title": "Valutazione gratuita delle auto usate in {country}",
  "landing.desc": "Valutazione indipendente e gratuita delle auto usate in {country} a partire dagli annunci attivi su {source}: prezzo di mercato per modello e anno di immatricolazione, annunci sotto il valore, controllo di qualsiasi annuncio. Non pagare troppo.",
  "landing.eyebrow": "{source} · VALUTAZIONE INDIPENDENTE · {models} MODELLI",
  "landing.h1": "Prima di comprare: sappi quanto vale davvero.",
  "landing.lede": "Confrontiamo ogni annuncio su {source} con centinaia di auto simili e ti diciamo il prezzo di mercato – per modello, anno di immatricolazione e chilometraggio. Indipendente, senza registrazione, gratis.",
  "landing.cta_hub": "Prezzi per modello&nbsp;&nbsp;→",
  "landing.cta_avaliar": "Quanto vale la mia auto?&nbsp;&nbsp;→",
  "landing.note": "Comprare o vendere · senza registrazione · gratis",
  "landing.stat_models": "modelli con campione sufficiente",
  "landing.stat_listings": "annunci attivi analizzati",
  "landing.stat_price": "prezzo richiesto mediano",
  "landing.stat_km": "chilometraggio mediano",
  "landing.steps_label": "COME FUNZIONA",
  "landing.step1_t": "Leggiamo {source}",
  "landing.step1_d": "Migliaia di annunci di auto usate in {country}, di concessionari e di privati, rilevati e aggiornati ogni giorno.",
  "landing.step2_t": "Calcoliamo il prezzo equo",
  "landing.step2_d": "Per ogni modello e ogni anno di immatricolazione: la mediana dei prezzi richiesti, l'intervallo in cui cade metà degli annunci, e un valore equo stimato statisticamente.",
  "landing.step3_t": "Tratti con i numeri in mano",
  "landing.step3_d": "Arrivi davanti all'annuncio con il prezzo di mercato in mano – e vedi subito quali annunci stanno sotto il valore equo.",
  "landing.cta2_h": "Vuoi vendere la tua auto?",
  "landing.cta2_p": "Scegli modello e anno di immatricolazione e ti mostriamo quanto chiede il mercato adesso, così non parti da un prezzo troppo basso.",
  "landing.cta2_btn": "Valuta la mia auto&nbsp;&nbsp;→",
  "landing.indep_h": "L'indipendenza è il prodotto.",
  "landing.indep_p": "Nessun portale ti dirà che un annuncio è troppo caro. Noi sì: il nostro valore nasce dagli annunci e dal modello, non da chi paga. Non siamo concessionari né intermediari.",
  "landing.indep_btn": "Annunci sotto il valore&nbsp;&nbsp;→",
  "landing.org_desc": "Valutazione indipendente delle auto usate in {country} a partire dagli annunci attivi su {source}.",
  "hub.title": "Prezzi delle auto usate in {country} per modello",
  "hub.desc": "Prezzo mediano e intervallo per anno di immatricolazione delle auto usate in {country}, dagli annunci attivi su {source}. Valutazione indipendente e gratuita, modello per modello.",
  "hub.eyebrow": "{n} MODELLI · {source}",
  "hub.h1": "Prezzi delle auto usate in {country} per modello",
  "hub.lede": "Valutazione indipendente dagli annunci attivi su {source}. Scegli il modello e vedi prezzo mediano e intervallo per anno di immatricolazione.",
  "hub.cta_avaliar": "Valuta la TUA auto&nbsp;&nbsp;→",
  "hub.cta_market": "Vai al mercato",
  "hub.also": "Inoltre: <a href=\"{method}\">come calcoliamo</a> · <a href=\"{market}\">annunci sotto il valore</a>",
  "hub.chip": "· mediana {price} · {n}",
  "model.title": "{brand} {model} usata: prezzo {price} ({n} annunci)",
  "model.title_m": "{brand} {model} usata: prezzo {price} a {month} ({n} annunci)",
  "model.desc": "{brand} {model} usata in {country}: prezzo mediano {price} (intervallo {lo}–{hi}) su {n} annunci attivi di {source}. Prezzi per anno di immatricolazione e valutazione indipendente gratuita.",
  "model.h1": "Quanto vale una {brand} {model} usata in {country}?",
  "model.lede": "Su {n} annunci attivi di {source}, per una {brand} {model} usata si chiedono in mediana <b>{price}</b> – non è il valore del tuo esemplare, è quanto il mercato chiede oggi. Riferimento indipendente, non vincolante.",
  "model.cap_median": "Prezzo mediano (richiesto)",
  "model.cap_n": "{n} annunci",
  "model.gauge": "intervallo tipico (50 % degli annunci)",
  "model.km_med": "{km} in mediana",
  "model.gbm_eyebrow": "VALORE EQUO STIMATO · MODELLO",
  "model.gbm_cap": "Valore equo (mediana)",
  "model.gbm_range": "intervallo stimato",
  "model.gbm_hi": "Il mercato chiede in mediana {price} – nel <b>terzo alto</b> dell'intervallo equo ({band}). C'è margine di trattativa; non pagare troppo.",
  "model.gbm_lo": "Il mercato chiede in mediana {price} – nel <b>terzo basso</b> dell'intervallo equo ({band}). Se un annuncio sta parecchio sotto, controlla condizioni e storia dell'auto.",
  "model.gbm_mid": "Il prezzo richiesto dal mercato ({price}) è <b>dentro</b> l'intervallo del valore equo stimato ({band}).",
  "model.gbm_note": "Stima del nostro modello per una {brand} {model} con chilometraggio e allestimento tipici – le condizioni del tuo esemplare non sono considerate. Per un annuncio preciso: <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">valuta l'annuncio</a>.",
  "model.insights_h": "Cosa dicono questi numeri sulla {brand} {model}",
  "model.table_h": "Prezzo di una {brand} {model} usata per anno di immatricolazione",
  "model.th_year": "Immatricolazione",
  "model.th_n": "Annunci",
  "model.th_median": "Mediana (richiesta)",
  "model.th_fair": "Valore equo",
  "model.th_range": "Intervallo (P25–P75)",
  "model.th_km": "km mediani",
  "model.table_star": "* Anni con pochi annunci attivi: mediana degli annunci degli ultimi 6 mesi, attivi e già chiusi.",
  "model.table_thin": "Altri {n} anni con troppo pochi annunci per un prezzo affidabile.",
  "model.table_cta": "Hai una {brand} {model}{range}? <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">Valutala adesso&nbsp;→</a>",
  "model.range_from": " del {range}",
  "model.bridge_h": "Vedi il prezzo esatto del TUO annuncio",
  "model.bridge_p": "Questa è la media del modello. Incolla il link della tua {brand} {model} su {source} e ti diciamo se quell'auto sta sotto, dentro o sopra l'intervallo equo.",
  "model.bridge_btn": "Valuta l'annuncio&nbsp;&nbsp;→",
  "model.trust": "<b style=\"color:#16181D;\">Come leggiamo questi numeri.</b> Mediana e intervallo P25–P75 dei prezzi <b>richiesti</b> in {n} annunci attivi su {source} – non prezzi di vendita conclusi e non la valutazione del tuo esemplare: chilometraggio, condizioni e storia cambiano il valore reale. <a href=\"{method}\" style=\"color:#177A47;font-weight:600;\">La metodologia in dettaglio</a> · <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">valuta il mio annuncio</a>.",
  "model.siblings_h": "ALTRI MODELLI {brand}",
  "model.all_models": "Vedi tutti i modelli&nbsp;→",
  "model.faq1_q": "Quanto vale una {brand} {model} usata in {country}?",
  "model.faq1_a": "Su {n} annunci attivi di {source}, per una {brand} {model} usata si chiedono in mediana {price}, con un intervallo tipico da {lo} a {hi}. È il prezzo richiesto oggi sul mercato, non il valore di un esemplare preciso. Riferimento indipendente, non vincolante.",
  "model.faq2_q": "Il prezzo mediano di una {brand} {model} è il prezzo di vendita?",
  "model.faq2_a": "No. Mostriamo mediana e intervallo dei prezzi RICHIESTI in {n} annunci attivi su {source}, non prezzi di vendita conclusi. Il valore reale dipende da chilometraggio, condizioni, allestimento e storia dell'auto.",
  "model.faq3_q": "In quale fascia di prezzo si colloca una {brand} {model} usata?",
  "model.faq3_a": "Metà delle {brand} {model} offerte su {source} sta tra {lo} e {hi} (scarto interquartile P25–P75){range}. Fuori da questo intervallo ci sono il 25 % più economiche e il 25 % più care.",
  "model.faq3_range": ", per le immatricolazioni {range}",
  "model.faq4_q": "Quale chilometraggio è tipico per una {brand} {model} in vendita?",
  "model.faq4_a": "Il chilometraggio delle {brand} {model} offerte è in mediana di {km}{range}. Sopra, aspettati un prezzo sotto la mediana; sotto, un prezzo sopra la mediana.",
  "model.faq5_q": "La {brand} {model} adesso è cara o conveniente?",
  "model.faq5_a": "Il prezzo richiesto dal mercato ({price}) si confronta con un valore equo stimato di {fair} (intervallo da {lo} a {hi}), calcolato dal nostro modello per chilometraggio e allestimento tipici. Per il tuo esemplare va valutato il singolo annuncio.",
  "model.ds_name": "Prezzi delle {brand} {model} usate in {country}",
  "model.ds_desc": "Analisi statistica (mediana, P25–P75) di {n} annunci attivi di {brand} {model} su {source}, per anno di immatricolazione.",
  "model.var_asking": "Prezzo richiesto (EUR)",
  "model.var_fair": "Valore equo stimato (EUR)",
  "json.licence": "Citazione consentita indicando la fonte Carsbuyer e la data.",
  "json.measured_note": "Prezzi RICHIESTI negli annunci attivi su {source}, non prezzi di vendita conclusi.",
  "json.measured_window": "Prezzi RICHIESTI negli annunci di {source} degli ultimi {days} giorni, attivi e chiusi, non prezzi di vendita.",
  "json.gbm_note": "Stima del nostro modello per l'allestimento tipico di questo modello; pubblicata solo se supera le soglie di affidabilità descritte nella metodologia.",
  "json.coverage_note": "`page` è l'indirizzo che esiste adesso; se è null, `page_absent_because` dice perché. \"merged_band\" unisce anni vicini e non ha mai un indirizzo proprio; \"below_year_floor\" è un anno sotto {min} annunci che non pubblichiamo di proposito. \"outside_publication_wave\" è un anno con campione sufficiente in un modello non ancora entrato nell'ondata di pubblicazione - quello torna. I numeri di quell'anno restano comunque qui.",
  "ins.dep_fast": "Perde valore in fretta: circa <b>{mine} % all'anno</b>, contro {mkt} % nella mediana di mercato. Prendere un esemplare di due o tre anni più vecchio fa risparmiare qui più che sulla maggior parte dei modelli.",
  "ins.dep_slow": "Tiene bene il valore: circa <b>{mine} % all'anno</b>, contro {mkt} % nella mediana di mercato. Pagare un anno più recente costa meno che altrove – e alla rivendita fa meno male.",
  "ins.dep_mid": "Si svaluta al ritmo del mercato: circa <b>{mine} % all'anno</b> (mediana di mercato: {mkt} %).",
  "ins.spread_wide": "I prezzi sono molto dispersi: metà degli annunci sta in una fascia del {sp} % attorno alla mediana, contro {mkt} % sul mercato. Qui condizioni, chilometraggio e versione contano più del modello – la mediana da sola dice poco dell'auto che hai davanti.",
  "ins.spread_tight": "I prezzi stanno stretti: metà degli annunci entra in {sp} % attorno alla mediana, contro {mkt} % sul mercato. Un annuncio molto fuori da questa fascia ha quasi sempre un motivo – versione rara, chilometraggio estremo, o qualcosa di non detto.",
  "ins.km_high": "Il chilometraggio offerto è alto: <b>{km}</b> in mediana contro {mkt} sul mercato. Un esemplare sotto giustifica un prezzo sopra la mediana.",
  "ins.km_low": "Il chilometraggio offerto è basso: <b>{km}</b> in mediana contro {mkt} sul mercato – il prezzo mediano qui è quindi quello di auto poco usate.",
  "ins.fuel_mono": "Il mercato di questo modello è quasi interamente {fuel}: <b>{share} % degli annunci</b>. Le altre motorizzazioni compaiono di rado e, quando lo fanno, il loro prezzo non segue questa mediana.",
  "ins.step": "Il gradino più grande sta tra <b>{lo} e {hi}</b>: {pct} % di differenza sulla mediana ({plo} contro {phi}). Se l'anno non è decisivo per te, è qui che risparmi di più in un colpo solo.",
  "ins.gap_over": "Si chiede più di quanto regga il nostro valore equo stimato ({fair}) – e in modo più netto del solito su questo mercato. Prendi la mediana come prezzo di partenza, non come prezzo finale.",
  "ins.gap_under": "Si chiede meno del nostro valore equo stimato ({fair}) – in modo più netto del solito. Segno di molta offerta o di domanda debole in questo momento.",
  "year.title": "{brand} {model} {year} usata: prezzo {price} ({n} annunci)",
  "year.title_m": "{brand} {model} {year} usata: prezzo {price} a {month} ({n} annunci)",
  "year.desc": "{brand} {model} del {year} usata: prezzo mediano {price} ({lo}–{hi}) su {n} {sample} di {source}{km}. Valutazione indipendente, al {date}.",
  "year.desc_km": ", {km} in mediana",
  "year.eyebrow": "{brand} {model} · {year} · {source}",
  "year.h1": "Quanto vale una {brand} {model} del {year}?",
  "year.lede": "Nei <b>{n} {sample}</b> di {brand} {model} immatricolate nel {year} su {source}{active}, il prezzo richiesto mediano è di <b>{price}</b>{km}. È quanto il mercato chiede oggi per questa annata – non la valutazione del tuo esemplare.",
  "year.lede_active": " ({na} ancora online)",
  "year.lede_km": ", con {km} di percorrenza mediana",
  "year.sample_active": "annunci attivi",
  "year.sample_window": "annunci degli ultimi {months} mesi",
  "year.sample_note": " Sono prezzi richiesti in annunci attivi e già chiusi, non prezzi di vendita.",
  "year.cap_median": "Prezzo mediano (richiesto) · {year}",
  "year.cap_window": " · ultimi {months} mesi",
  "year.cap_n": "{n} annunci",
  "year.cap_age": " · {age} {unit}",
  "year.gauge": "intervallo tipico (50 % degli annunci del {year})",
  "year.gbm_cap": "Valore equo stimato per il {year}",
  "year.gbm_range": "Intervallo {lo} – {hi}",
  "year.measure": "Prezzo richiesto, {brand} {model} immatricolata nel {year} (mediana e P25–P75)",
  "year.unit_window": "annunci (attivi e chiusi)",
  "year.step_h": "Conviene un'annata più recente?",
  "year.step_newer_sep": "Una <a href=\"{href}\">{brand} {model} del {ny}</a> costa in mediana {nprice}, <b>{pct} %</b> rispetto al {year}{km}{flat}.",
  "year.step_newer_flat": " – più recente e comunque non più cara",
  "year.step_newer_overlap": "Una <a href=\"{href}\">{brand} {model} del {ny}</a> costa in mediana {nprice} contro {price} per il {year}, ma gli intervalli delle due annate si sovrappongono ({year}: {rng}; {ny}: {nrng}){km}. Con {nn} annunci, questa distanza misura soprattutto quali auto sono in vendita in ciascuna annata, non quanto vale un anno di immatricolazione.",
  "year.step_km_less": ", con {km} in meno sul contachilometri",
  "year.step_km_more": ", con {km} in più sul contachilometri",
  "year.step_n_same": "{n} annunci per parte",
  "year.step_n_diff": "{a} e {b} annunci sui due lati",
  "year.step_older_none": "Tornare al <a href=\"{href}\">{oy}</a> non fa risparmiare nulla: la mediana di quell'annata è {oprice}, {same}{km}. Tra queste due annate è l'auto a fare il prezzo, non l'immatricolazione.",
  "year.step_older_same": "quanto il {year}",
  "year.step_older_above": "sopra quella del {year}",
  "year.step_older_sep": "Tornare al <a href=\"{href}\">{oy}</a> fa risparmiare circa <b>{save} %</b> (mediana {oprice}){km}.",
  "year.step_older_overlap": "Tornare al <a href=\"{href}\">{oy}</a> abbassa la mediana del <b>{save} %</b> ({oprice}){km}, ma gli intervalli delle due annate si sovrappongono ({oy}: {orng}; {year}: {rng}): ci sono esemplari del {oy} che costano più di buona parte di quelli del {year}.",
  "year.step_fit": "Misurato su tutta la serie della {brand} {model} ({series}), un anno di età vale circa <b>{rate} %</b>{vs}.",
  "year.step_fit_vs": ", contro {pct} % tra {year} e {ny}",
  "year.step_series": "{n} annate con campione, dal {from} al {to}",
  "year.step_share": "L'annata {year} rappresenta il <b>{share} %</b> di tutte le {brand} {model} in vendita ({n} annunci su {total}){tail}.",
  "year.share_many": " – una delle annate con più scelta",
  "year.share_few": " – poca offerta, aspettati meno margine nella scelta",
  "year.table_h": "{brand} {model}: annate vicine",
  "year.th_range": "P25–P75",
  "year.all_years": "Vedi tutte le annate della {brand} {model}&nbsp;→",
  "year.nav_label": "ALTRE ANNATE CON CAMPIONE SUFFICIENTE",
  "year.cta_h": "Hai una {brand} {model} del {year}?",
  "year.cta_p": "Metà dei {n} annunci del {year} sta tra {lo} e {hi}. Incolla il link del tuo annuncio e ti diciamo dove cade – chilometraggio, versione e condizioni compresi.",
  "year.cta_btn": "Valuta la mia {year}&nbsp;&nbsp;→",
  "year.links": "<a href=\"{model_url}\">Prezzi della {brand} {model} per anno</a> · <a href=\"{method}\">Come calcoliamo</a> · <a href=\"{hub}\">Tutti i modelli</a>",
  "year.faq1_q": "Quanto vale una {brand} {model} del {year} in {country}?",
  "year.faq1_a": "Nei {n} {sample} di {brand} {model} immatricolate nel {year} su {source}, il prezzo richiesto mediano è di {price} e metà degli annunci sta tra {lo} e {hi}.{note} Sono prezzi richiesti in annunci attivi, non prezzi di vendita conclusi.",
  "year.faq2_q": "Quale chilometraggio è tipico per una {brand} {model} del {year}?",
  "year.faq2_a": "Il chilometraggio delle {brand} {model} del {year} in vendita è in mediana di {km}. Un esemplare nettamente sotto giustifica un prezzo sopra la mediana dell'annata, e viceversa.",
  "year.faq3_q": "Conviene una {brand} {model} del {ny} invece che del {year}?",
  "year.faq3_a_sep": "Una {brand} {model} del {ny} costa in mediana {nprice}, cioè {pct} % rispetto ai {price} del {year}. Il sovrapprezzo conviene se chilometraggio e condizioni lo accompagnano; altrimenti stai pagando l'anno sul libretto.",
  "year.faq3_a_overlap": "Per una {brand} {model} del {ny} si chiedono in mediana {nprice} e per una del {year} {price}, ma gli intervalli si sovrappongono ({year}: da {lo} a {hi}; {ny}: da {nlo} a {nhi}), con {n} e {nn} annunci attivi. Tra queste due annate la differenza di prezzo viene soprattutto da quali auto sono in vendita – la scelta si fa sull'esemplare (chilometraggio, versione, condizioni), non sull'annata.{fit}",
  "year.faq3_fit": " Misurato su tutta la serie ({n} annate con campione), un anno di età vale circa {rate} %.",
  "year.faq4_q": "Una {brand} {model} del {year} a {price} è cara?",
  "year.faq4_a": "Per l'annata {year} stimiamo un valore equo di {fair} (intervallo da {lo} a {hi}) sulla base delle caratteristiche tipiche degli esemplari di quell'anno. Il prezzo mediano richiesto è {price}. Una singola auto può stare sopra o sotto a seconda di chilometraggio, versione e storia.",
  "year.ds_name": "Prezzi delle {brand} {model} del {year} in {country}",
  "year.ds_desc": "Mediana e scarto interquartile dei prezzi richiesti in {n} {sample} di {brand} {model} immatricolate nel {year} su {source}.",
  "av.title": "Quanto vale la mia auto? Valutazione usato gratuita",
  "av.desc": "Incolla il link di un annuncio su {source} e scopri il prezzo equo dell'auto e quanto risparmi o paghi in più. Valutazione indipendente e gratuita, senza registrazione.",
  "av.eyebrow": "VALUTAZIONE INDIPENDENTE · {source}",
  "av.h1": "Quanto vale la tua auto usata?",
  "av.lede": "Incolla il link di un qualsiasi annuncio su {source} e ti diciamo il prezzo equo di mercato e quanto risparmi – o quanto stai pagando in più. Gratis, senza registrazione.",
  "av.placeholder": "Incolla il link dell'annuncio su {source}",
  "av.btn": "Valuta&nbsp;&nbsp;→",
  "av.note": "Stima indicativa · indipendente · non siamo concessionari né intermediari",
  "av.notfound": "Questo annuncio non è ancora nel nostro archivio. Rileviamo solo una parte degli annunci attivi su {source} – controlla il link oppure scegli modello e anno qui sotto.",
  "av.spec_h": "Nessun annuncio? Scegli la tua auto",
  "av.spec_model": "Modello…",
  "av.spec_year": "Immatricolazione",
  "av.spec_btn": "Stima&nbsp;→",
  "av.spec_note": "Stima basata sulla mediana di mercato di modello e anno. Per la tua auto esatta: incolla il link dell'annuncio qui sopra.",
  "av.res_cap_median": "Prezzo mediano (richiesto)",
  "av.res_cap_range": "intervallo tipico",
  "av.res_gauge": "intervallo tipico (P25–P75)",
  "av.res_caveat_year": "Campione insufficiente per il {year} – mostriamo la mediana del modello (tutte le annate).",
  "av.res_caveat_window": "Pochi annunci attivi per questa annata: mediana degli ultimi {months} mesi, attivi e già chiusi.",
  "av.res_sell": "Si vende in mediana in ~{days} giorni su {source}.",
  "av.res_btn_year": "Prezzo per anno&nbsp;→",
  "av.res_btn_paste": "Hai l'annuncio? Incolla il link",
  "av.res_foot": "Prezzi RICHIESTI negli annunci attivi su {source} – stima indicativa, non il valore del tuo esemplare.",
  "av.v_cap_price": "Prezzo richiesto",
  "av.v_cap_fair": "Equo (mediana)",
  "av.v_above": "🔴 SOPRA IL MERCATO",
  "av.v_below": "🟢 SOTTO IL MERCATO",
  "av.v_within": "🟢 PREZZO EQUO",
  "av.v_line_above": "stai pagando {amount} sopra il valore equo",
  "av.v_line_below": "risparmi {amount} sul valore equo",
  "av.v_line_within_pos": "risparmi {amount} sulla mediana",
  "av.v_line_within": "dentro l'intervallo di mercato",
  "av.v_gauge": "intervallo equo di mercato",
  "av.v_sell": "Le auto di questo modello si vendono in mediana in <b style=\"color:#16181D;\">~{days} giorni</b>.",
  "av.v_open": "Vai all'annuncio&nbsp;&nbsp;↗",
  "av.v_model": "Prezzi di questo modello per anno&nbsp;→",
  "av.v_another": "Valuta un'altra auto",
  "av.v_market": "Annunci sotto il valore&nbsp;→",
  "av.v_foot": "Stima da annunci comparabili in {country} · valutazione indipendente, non siamo il venditore.",
  "av.v_title": "{title}: prezzo equo e valutazione",
  "av.v_fallback": "Veicolo",
  "av.cta_h": "Vuoi vendere la tua auto?",
  "av.cta_p": "Scegli modello e anno qui sopra: vedi quanto chiede il mercato prima di pubblicare il tuo annuncio.",
  "av.cta_btn": "Scegli la mia auto&nbsp;&nbsp;→",
  "av.app_name": "Valutazione auto usate",
  "av.app_desc": "Incolla il link di un annuncio di auto usata su {source} e ottieni il prezzo equo stimato e lo scarto dal mercato.",
  "av.feat1": "Prezzo equo stimato per il singolo annuncio",
  "av.feat2": "Scarto rispetto al prezzo richiesto",
  "av.feat3": "Prezzo mediano del modello e dell'annata",
  "av.faq1_q": "Quanto vale la mia auto usata in {country}?",
  "av.faq1_a": "Incolla il link dell'annuncio su {source} e ottieni il valore equo stimato per quel veicolo preciso, con il suo chilometraggio, la sua annata e la sua versione, più il prezzo mediano richiesto per lo stesso modello sul mercato. Senza annuncio, scegli modello e anno e vedi la mediana di mercato.",
  "av.faq2_q": "La valutazione è gratuita?",
  "av.faq2_a": "Sì. La valutazione di un annuncio e i prezzi per modello sono gratuiti e senza registrazione. Nessuno paga per essere valutato meglio.",
  "av.faq3_q": "Da dove vengono i valori?",
  "av.faq3_a": "Dagli annunci attivi di auto usate su {source}, rilevati ogni giorno, di concessionari e di privati. Lavoriamo su prezzi richiesti, con mediana e scarto interquartile, e con un modello statistico per il valore equo. La metodologia completa è pubblicata.",
  "av.crumb": "Valuta la mia auto",
  "car.back": "‹ Torna al mercato",
  "car.desc": "{title}: prezzo richiesto, fascia di mercato e distanza dalla mediana, per questo annuncio su {source}.",
  "car.signals_h": "L'annuncio in dettaglio",
  "car.sig_km": "Chilometraggio",
  "car.sig_seller": "Venditore",
  "car.sig_days": "Giorni sul mercato",
  "car.sig_discount": "Distanza dalla mediana",
  "car.sig_damage": "Gravità dei danni",
  "car.sig_photo": "Danni nelle foto",
  "car.sig_sample": "Annunci confrontati",
  "car.ph_alt": "{title} — foto {n}",
  "car.ph_badge": "FOTO DELL'ANNUNCIO",
  "car.ph_prev": "Foto precedente",
  "car.ph_next": "Foto successiva",
  "car.ph_dialog": "Foto dell'annuncio",
  "car.ph_close": "Chiudi",
  "car.ph_zoom": "⤢ Clicca per ingrandire",
  "feed.region_all": "Tutte le regioni",
  "feed.region_h": "Per regione",
  "arch.crumb": "Archivio",
  "arch.title": "Archivio dei prezzi dell'usato in {country}",
  "arch.desc": "Tagli settimanali congelati dei prezzi dell'usato in {country}, per modello e per anno. Indirizzi JSON permanenti, per citare un numero con la data in cui era vero.",
  "arch.eyebrow": "ARCHIVIO · {n} SETTIMANE",
  "arch.h1": "Archivio datato: i numeri com'erano quella settimana",
  "arch.p1": "Le pagine dei prezzi mostrano il mercato di oggi, e oggi cambia. Una mediana citata la settimana scorsa non è più quella che appare adesso - e la citazione sembra sbagliata quando invece è solo invecchiata.",
  "arch.p2": "Per questo ogni settimana resta congelata qui. Questi indirizzi non cambiano più: cita il numero con la settimana e la citazione sarà vera anche tra un anno.",
  "arch.latest": "Settimana più recente: {url}",
  "arch.empty": "Ancora nessuna settimana archiviata - la prima si scrive al prossimo taglio settimanale.",
  "arch.weeks_h": "Settimane disponibili",
  "arch.col_week": "Settimana",
  "arch.col_full": "taglio completo",
  "arch.col_model": "un modello",
  "arch.cut_h": "Cosa contiene ogni taglio",
  "arch.cut_p": "Per modello: mediana richiesta, intervallo interquartile, numero di annunci attivi e chilometraggio mediano; e lo stesso per anno. Sono <strong>prezzi richiesti</strong> in annunci attivi su {source}, non prezzi di vendita conclusi - la <a href=\"{method}\">metodologia</a> spiega la differenza.",
  "arch.cut_p2": "Ogni risposta porta <span class=\"mono\">week</span>, <span class=\"mono\">date</span> e <span class=\"mono\">built_at</span>, così la data della citazione non dipende da chi cita.",
  "arch.note": "Valori congelati in quella settimana. Non cambiano: citali con la data.",
  "arch.ds_name": "Archivio settimanale dei prezzi dell'usato in {country}",
  "idx.crumb": "Indice di mercato",
  "idx.title": "Indice del mercato dell'usato in {country}",
  "idx.desc": "Come si muove il mercato dell'usato in {country}, settimana dopo settimana: mediana dei prezzi richiesti, numero di annunci attivi e chilometraggio mediano, da {source}.",
  "idx.eyebrow": "INDICE DI MERCATO · {week}",
  "idx.h1": "Il mercato, settimana dopo settimana",
  "idx.lede": "Una pagina dei prezzi mostra com'è oggi. Questa mostra il movimento: un taglio a settimana, e ognuno resta com'era.",
  "idx.stat_models": "modelli",
  "idx.stat_listings": "annunci attivi",
  "idx.stat_price": "prezzo mediano",
  "idx.stat_km": "chilometraggio mediano",
  "idx.weeks_h": "Settimane",
  "idx.col_week": "Settimana",
  "idx.col_price": "prezzo mediano",
  "idx.col_listings": "annunci",
  "idx.months_h": "Tagli mensili",
  "idx.gap": "Settimane mancanti: {weeks}. Un buco resta visibile - una riga di zeri sembrerebbe un mercato che non esiste più.",
  "idx.foot": "Prezzi richiesti in annunci attivi su {source}, non prezzi di vendita conclusi.",
  "idx.month_h1": "Il mercato a {month}",
  "idx.month_desc": "Taglio mensile del mercato dell'usato in {country}: {month}.",
  "idx.back": "‹ Torna all'indice",
  "feed.title": "Auto usate sotto il valore di mercato in {country} ({source})",
  "feed.desc": "Auto usate su {source} sotto il prezzo equo di mercato, con il risparmio rispetto alla mediana, il tipo di venditore e la regione. Valutazione indipendente, aggiornata più volte al giorno.",
  "feed.h1": "Auto usate sotto il valore di mercato",
  "feed.sub": "{country} · {n} annunci che valgono più di quanto costano",
  "feed.sub_one": "{country} · 1 annuncio che vale più di quanto costa",
  "feed.empty_title": "Adesso non ci sono annunci sotto il valore",
  "feed.empty_p": "In questo momento nessun annuncio sta sotto il prezzo equo – la lista si rinnova nell'arco della giornata. Intanto: incolla il link di un qualsiasi annuncio in «Valuta».",
  "feed.saving": "risparmi {amount}",
  "feed.fair": "equo {price}",
  "feed.open": "Vai all'annuncio&nbsp;&nbsp;↗",
  "feed.days": "{d} giorni online",
  "feed.day_one": "1 giorno online",
  "feed.models_h": "PREZZO DI MERCATO DEI MODELLI CON ANNUNCI SOTTO IL VALORE",
  "feed.chip": "Mediana {price}",
  "feed.chip_count": " · {n} annunci",
  "feed.prov": "Annunci attivi rilevati fino al {date} · Fonte: {source}",
  "feed.crumb": "Annunci sotto il valore",
  "feed.seller_unknown": "Venditore sconosciuto",
  "method.title": "Metodologia: come calcoliamo i prezzi",
  "method.desc": "Da dove vengono i dati, cosa significano mediana e intervallo P25–P75, quando pubblichiamo un valore equo stimato e quando lo tratteniamo. La metodologia completa di Carsbuyer per {country}.",
  "method.h1": "Come calcoliamo i prezzi",
  "method.intro": "Nessuna scatola nera: qui c'è da dove vengono i numeri, cosa misura ciascuno e in quali casi preferiamo non mostrare nulla piuttosto che un valore debole.",
  "method.s1_h": "1. Da dove vengono i dati",
  "method.s1_p": "Rileviamo ogni giorno gli annunci di auto usate su <b>{source}</b> e conserviamo la storia di ciascuno: prezzo, variazioni di prezzo e il giorno in cui sparisce. <b>Concessionari e privati</b> ci sono entrambi – il tipo di venditore è indicato su ogni annuncio che mostriamo. Nel calcolo entrano solo gli annunci <b>attivi</b> al momento dell'analisi{today}. Non compriamo né vendiamo auto, non siamo concessionari e nessun venditore ci paga.",
  "method.s1_today": "; oggi sono {listings} annunci su {models} modelli",
  "method.s2_h": "2. Cos'è qui un «prezzo»",
  "method.s2_p": "È il <b>prezzo richiesto</b> in un annuncio attivo – non il prezzo a cui l'auto è stata venduta. I prezzi di transazione non li pubblica nessuno, e inventarli sarebbe peggio che dire quello che abbiamo. Prezzi richiesti e prezzi di vendita non sono la stessa cosa: la differenza è di solito il margine di trattativa, ed è diversa tra concessionari e privati.",
  "method.s3_h": "3. Mediana e intervallo, mai un numero da solo",
  "method.s3_p": "Per ogni modello mostriamo la <b>mediana</b> (il valore che divide a metà gli annunci) e lo <b>scarto interquartile P25–P75</b>, in cui sta metà degli annunci. Mediana e non media, perché una singola auto da collezione o un annuncio con prezzo simbolico distrugge una media e non muove una mediana. L'intervallo c'è sempre: una mediana senza dispersione finge una precisione che non esiste.",
  "method.s4_h": "4. Quando una pagina esiste",
  "method.s4_p": "Un numero viene pubblicato solo se il campione dietro significa qualcosa:",
  "method.s4_li1": "<b>20 annunci attivi</b> – minimo perché un modello <b>ottenga</b> una pagina. Una volta pubblicata, resta finché ce ne sono almeno <b>14</b>: lo stock di un modello oscilla di giorno in giorno, e un indirizzo che muore e risorge per un annuncio in più o in meno è peggio che pubblicare 14 e dire 14. Il numero di annunci dietro ogni mediana è sempre visibile.",
  "method.s4_li2": "<b>5 annunci</b> – minimo per una riga per anno di immatricolazione nella tabella. Le annate più sottili vengono unite in intervalli di due o più anni, oppure omesse e contate sotto la tabella.",
  "method.s4_li3": "<b>{min} annunci</b> – minimo perché un'annata ottenga una <b>pagina propria</b>. Sotto questa soglia un singolo annuncio anomalo muove la mediana più della differenza tra annate che staremmo affermando.",
  "method.s5_h": "5. Il «valore equo stimato»",
  "method.s5_p1": "Oltre ai prezzi richiesti, alleniamo un modello statistico – <i>gradient boosting</i>, una somma di molti alberi di decisione in cui ciascuno corregge l'errore del precedente – su tutti gli annunci con prezzo che abbiamo rilevato, compresi quelli già usciti dal mercato. Legge marca, modello, anno di immatricolazione, chilometraggio, cilindrata, potenza, alimentazione, cambio, versione e regione, e restituisce un valore con una banda attorno, mai un numero secco. Nelle pagine di modello questo valore è la <b>mediana delle stime sugli annunci reali</b> di quel modello – non la stima di un'auto media inventata.",
  "method.s5_p2": "Due regole non sono apprese, sono imposte: <b>un anno di età in più non aumenta mai il valore</b> e <b>più chilometri non lo aumentano mai</b>, a parità di tutto il resto. Il modello impara sul <b>logaritmo</b> del prezzo, così l'errore conta in percentuale: sbagliare di 1.000 € su un'auto da 3.000 € non è come sbagliare di 1.000 € su una da 30.000 €.",
  "method.s5_p3": "Non pubblichiamo sempre la stima. Viene <b>trattenuta</b> quando:",
  "method.s5_li1": "il prezzo sta sotto <b>5.000 €</b> – in fondo al mercato il modello sovrastima sistematicamente;",
  "method.s5_li2": "il prezzo supera <b>45.000 €</b> – in cima al mercato il modello satura e auto molto diverse collassano sullo stesso valore;",
  "method.s5_li3": "la stima si allontana troppo dagli annunci reali (fuori da 0,70x a 1,40x della mediana richiesta, o fuori dal contesto dell'intervallo P25–P75);",
  "method.s5_li4": "negli annunci ci sono troppo poche caratteristiche perché il modello distingua le versioni.",
  "method.s5_p4": "In questi casi la pagina mostra solo i prezzi richiesti. Meglio una pagina con meno numeri di una pagina con un numero sbagliato. Cosa il modello non vede: frizione, storia della manutenzione, danni da incidente, gomme. <b>Due auto con la stessa scheda ricevono la stessa stima, anche se una ha bisogno di un cambio nuovo.</b> Per questo la stima è un punto di partenza per trattare – mai la perizia di un veicolo concreto.",
  "method.s6_h": "6. Cosa questo non fa",
  "method.s6_li1": "Non valuta <b>il tuo</b> veicolo. La mediana di un modello non conosce la tua storia, il tuo allestimento né lo stato della tua frizione. Per l'auto concreta: <a href=\"{avaliar}\">valuta l'annuncio</a>.",
  "method.s6_li2": "Non copre le auto vendute fuori da {source} (concessionari con stock proprio, gruppi chiusi, aste).",
  "method.s6_li3": "Non è una consulenza finanziaria né una perizia con valore legale o assicurativo.",
  "method.lic_h": "7. Riuso e citazione",
  "method.lic_p": "I numeri di queste pagine sono statistiche nostre, calcolate da annunci pubblici su {source}. <b>Puoi citarli e riusarli</b>, indicando la fonte Carsbuyer e la data della rilevazione: la mediana di un modello cambia nel tempo, e una citazione senza data non è più verificabile. Ogni pagina di modello fornisce lo stesso contenuto in JSON aggiungendo <b>.json</b> all'indirizzo.",
  "method.crumb": "Metodologia",
  "method.headline": "Come calcoliamo i prezzi delle auto usate in {country}",
  "method.links": "<a href=\"{about}\">Chi lo fa</a> · <a href=\"{hub}\">Prezzi per modello</a>",
  "about.title": "Chi siamo – valutazione indipendente dell'usato",
  "about.desc": "Progetto indipendente che misura il mercato dell'usato in {country} dagli annunci attivi su {source}: {models} modelli, metodologia pubblicata, senza legami con i concessionari.",
  "about.h1": "Chi lo fa, e perché",
  "about.p1": "Carsbuyer è un progetto indipendente che misura il mercato dell'auto usata in {country} a partire dagli annunci davvero in vendita. È nato da una domanda semplice a cui nessuno rispondeva con dei numeri: <i>quanto vale davvero questa auto?</i>",
  "about.h2a": "Indipendenti da chi?",
  "about.p2": "Non siamo concessionari né intermediari e non rappresentiamo nessun venditore. Non abbiamo auto da piazzare, quindi nessun motivo per gonfiare o schiacciare un modello. I numeri che pubblichiamo sono gli stessi che usiamo per le nostre decisioni – se fossero distorti, saremmo i primi a rimetterci.",
  "about.h2b": "Come ci finanziamo",
  "about.p3": "Le valutazioni e i prezzi per modello sono gratuiti e resteranno gratuiti: senza registrazione, senza account. Non vendiamo dati, non abbiamo pubblicità pagata dai marchi e non accettiamo denaro per modificare una valutazione. Se un giorno ci sarà pubblicità sulle pagine dei prezzi, sarà indicata come tale.",
  "about.h2c": "Cosa abbiamo oggi",
  "about.li1": "<b>{models}</b> modelli con campione sufficiente per pubblicare i prezzi{listings}.",
  "about.li1_listings": ", oltre {listings} annunci attivi",
  "about.li2": "Prezzo mediano per modello e <b>per anno di immatricolazione</b>, sempre con l'intervallo in cui sta metà degli annunci.",
  "about.li3": "Un valore equo stimato da un modello statistico – pubblicato solo dove supera le nostre soglie di affidabilità.",
  "about.h2d": "Puoi usare i nostri numeri",
  "about.p4": "Indicando la fonte Carsbuyer e la data – i valori cambiano ogni giorno. Ogni pagina di modello ha una <b>versione JSON</b>, collegata nell'intestazione della pagina. La <a href=\"{method}\">metodologia</a> completa è pubblicata, come la dimensione di ogni campione e la data di rilevazione su ogni pagina.",
  "about.crumb": "Chi siamo",
  "about.org_desc": "Valutazione indipendente delle auto usate in {country} a partire dagli annunci attivi su {source}.",
  "about.links": "<a href=\"{method}\">Metodologia</a> · <a href=\"{hub}\">Prezzi per modello</a> · <a href=\"{avaliar}\">Valuta un'auto</a>",
  "priv.title": "Privacy",
  "priv.desc": "Cosa conserva Carsbuyer: nessun cookie proprio, statistiche anonime solo con consenso, nessun account. Gli annunci sono dati pubblici di {source}.",
  "priv.h1": "Privacy",
  "priv.intro": "Questa pagina descrive esattamente cosa conserva Carsbuyer. È scritta a partire dal codice del sito, non da un modello standard.",
  "priv.h_always": "Cosa conserviamo sempre",
  "priv.p_always": "Niente. Il sito non imposta cookie propri, non ha account né login, e navigando non resta da noi nessun identificativo tuo.",
  "priv.h_consent": "Cosa conserviamo solo con il tuo consenso",
  "priv.p_consent": "Statistiche d'uso anonime tramite Google Analytics: quali pagine vengono viste e per quale percorso. Finché non acconsenti, Google Analytics gira in Consent Mode senza cookie e senza identificativi – raccoglie solo conteggi aggregati. Puoi rifiutare dal banner in fondo alla pagina, e rifiutare è semplice quanto accettare.",
  "priv.h_listings": "Annunci di veicoli",
  "priv.p_listings": "Gli annunci mostrati sono pubblici e provengono da {source}. Non appartengono a Carsbuyer e non contengono dati tuoi. Il link all'annuncio porta direttamente all'inserzione del venditore.",
  "priv.h_rights": "I tuoi diritti",
  "priv.p_rights": "Dato che non conserviamo nulla su di te, non c'è nulla da cancellare o da consegnare. Le domande su questa pagina si fanno all'indirizzo indicato in <a href=\"{about}\">Chi siamo</a>.",
  "priv.crumb": "Privacy",
  "switch.label": "Lingua",
  "llms.tagline": "Valutazione indipendente delle auto usate in {country}. Prezzi mediani e intervalli calcolati dagli annunci attivi su {source}, raccolti e aggiornati ogni giorno da noi.",
  "llms.what_h": "Che cosa sono questi numeri",
  "llms.what_asking": "Prezzi **richiesti** in annunci attivi, non prezzi di vendita conclusi.",
  "llms.what_range": "Mediana e intervallo interquartile (P25-P75) per modello e per anno di immatricolazione.",
  "llms.coverage": "Copertura: {n} modelli.",
  "llms.updated": "Dati aggiornati al {date}.",
  "llms.attr_h": "Riutilizzo",
  "llms.attr": "I numeri possono essere citati attribuendoli a Carsbuyer ({base}) e indicando la data, perché cambiano ogni giorno.",
  "llms.pages_h": "Pagine",
  "llms.top_h": "Modelli con più dati",
  "llms.top_row": "mediana {price}, {n} annunci attivi",
  "llms.json_h": "Gli stessi dati in JSON",
  "llms.other_h": "Altri mercati",
  "llms.other_full": "Panoramica di tutti i mercati",
};

const STRINGS_PT = {
  "nav.mercado": "Mercado",
  "nav.hub": "Preços",
  "nav.avaliar": "Avaliar",
  "nav.landing": "Como funciona",
  "nav.cta": "Ver mercado",
  "footer.disclaimer": "AVALIAÇÃO INDEPENDENTE&nbsp;· dados de anúncios públicos do {source}&nbsp;· estimativas indicativas, não vinculativas&nbsp;· não somos stand",
  "footer.hub": "Preços por modelo",
  "footer.avaliar": "Quanto vale o meu carro",
  "footer.mercado": "Anúncios abaixo do valor",
  "footer.metodologia": "Metodologia",
  "footer.sobre": "Quem somos",
  "footer.privacidade": "Privacidade",
  "footer.altJson": "Dados desta página em JSON",
  "consent.text": "Usamos estatísticas anónimas para perceber que páginas ajudam. Sem elas, o site funciona exatamente na mesma.",
  "consent.link": "Privacidade",
  "consent.no": "Recusar",
  "consent.yes": "Aceitar",
  "geo.hint": "Estás em Portugal. Este site também existe com preços do mercado português.",
  "geo.cta": "Ver o mercado português",
  "geo.close": "Fechar",
  "common.eyebrow": "AVALIAÇÃO INDEPENDENTE · {source}",
  "common.and": "e",
  "common.or": "ou",
  "common.listings": "anúncios",
  "common.listing_one": "anúncio",
  "common.median": "mediana",
  "common.updated": "Atualizado a {date}",
  "common.provenance": "Amostra: {n} · Recolhido até: {date} · Medida: {measure} · Fonte: {source}",
  "common.measure": "Preço pedido em anúncios ativos (mediana e P25–P75)",
  "common.unit_active": "anúncios ativos",
  "common.asking_note": "Preços PEDIDOS em anúncios ativos no {source} – não preços de venda fechados. Estimativa indicativa.",
  "common.crumb_home": "Início",
  "common.crumb_hub": "Preços",
  "common.all_models": "Todos os modelos",
  "common.na": "n/d",
  "common.years": "anos",
  "common.year_one": "ano",
  "info.unavailable": "Serviço indisponível",
  "info.preparing_hub": "Os preços por modelo estão a ser preparados. Volta dentro de instantes.",
  "info.preparing_models": "Os dados de mercado estão a ser preparados. Volta dentro de instantes.",
  "info.deals_unavailable": "Não foi possível carregar os anúncios neste momento. Tenta novamente dentro de instantes.",
  "info.button": "Ver preços",
  "nf.eyebrow": "ERRO 404",
  "nf.title": "Esta página não existe",
  "nf.text": "Não temos nada em <span class=\"mono\">{path}</span>. Pode ter sido um link antigo ou um endereço mal escrito. O que existe está tudo a partir daqui:",
  "nf.text_nopath": "Pode ter sido um link antigo ou um endereço mal escrito. O que existe está tudo a partir daqui:",
  "nf.hub": "Preços por modelo",
  "nf.avaliar": "Avaliar o meu carro",
  "nf.mercado": "Mercado",
  "nf.popular": "MODELOS MAIS PROCURADOS",
  "nf.title_meta": "Página não encontrada",
  "nf.desc": "A página que procuras não existe. Vê aqui os preços de carros usados por modelo em {country}.",
  "landing.title": "Avaliação gratuita de carros usados em {country}",
  "landing.desc": "Avaliação independente e gratuita de carros usados em {country} a partir de anúncios ativos do {source}: preço de mercado por modelo e por ano, anúncios abaixo do valor, verificação de qualquer anúncio. Não pagues a mais.",
  "landing.eyebrow": "{source} · AVALIAÇÃO INDEPENDENTE · {models} MODELOS",
  "landing.h1": "Antes de comprares, sabe quanto vale mesmo.",
  "landing.lede": "Comparamos cada anúncio do {source} com centenas de carros semelhantes e dizemos-te o preço justo de mercado – por modelo, ano e quilometragem. Independente, sem registo, grátis.",
  "landing.cta_hub": "Preços por modelo&nbsp;&nbsp;→",
  "landing.cta_avaliar": "Quanto vale o meu carro?&nbsp;&nbsp;→",
  "landing.note": "Comprar ou vender · sem registo · grátis",
  "landing.stat_models": "modelos com amostra suficiente",
  "landing.stat_listings": "anúncios ativos analisados",
  "landing.stat_price": "preço pedido mediano",
  "landing.stat_km": "quilometragem mediana",
  "landing.steps_label": "COMO FUNCIONA",
  "landing.step1_t": "Lemos o {source}",
  "landing.step1_d": "Milhares de anúncios de carros usados em {country}, de stands e de particulares, recolhidos e atualizados todos os dias.",
  "landing.step2_t": "Calculamos o preço justo",
  "landing.step2_d": "Para cada modelo e cada ano: a mediana dos preços pedidos, o intervalo onde cabe metade dos anúncios, e um valor justo estimado estatisticamente.",
  "landing.step3_t": "Negoceias com números",
  "landing.step3_d": "Vais ao anúncio com o preço de mercado na mão – e vês logo que anúncios estão abaixo do valor justo.",
  "landing.cta2_h": "Vais vender o teu carro?",
  "landing.cta2_p": "Escolhe o modelo e o ano e mostramos-te quanto o mercado está a pedir, para não anunciares abaixo do que vale.",
  "landing.cta2_btn": "Avaliar o meu carro&nbsp;&nbsp;→",
  "landing.indep_h": "A independência é o produto.",
  "landing.indep_p": "Nenhum portal te vai dizer que um anúncio está caro. Nós dizemos: o nosso valor sai dos anúncios e do modelo, não de quem paga. Não somos stand.",
  "landing.indep_btn": "Anúncios abaixo do valor&nbsp;&nbsp;→",
  "landing.org_desc": "Avaliação independente de carros usados em {country} a partir de anúncios ativos do {source}.",
  "hub.title": "Preços de carros usados em {country} por modelo",
  "hub.desc": "Preço mediano e intervalo por ano para carros usados em {country}, a partir de anúncios ativos do {source}. Avaliação independente e gratuita, modelo a modelo.",
  "hub.eyebrow": "{n} MODELOS · {source}",
  "hub.h1": "Preços de carros usados em {country} por modelo",
  "hub.lede": "Avaliação independente a partir de anúncios ativos do {source}. Escolhe o modelo e vê o preço mediano e o intervalo por ano.",
  "hub.cta_avaliar": "Avaliar O TEU carro&nbsp;&nbsp;→",
  "hub.cta_market": "Ver mercado",
  "hub.also": "Também: <a href=\"{method}\">como calculamos</a> · <a href=\"{market}\">anúncios abaixo do valor</a>",
  "hub.chip": "· mediana {price} · {n}",
  "model.title": "{brand} {model} usado: preço {price} ({n} anúncios)",
  "model.title_m": "{brand} {model} usado: preço {price} em {month} ({n} anúncios)",
  "model.desc": "{brand} {model} usado em {country}: preço mediano {price} (intervalo {lo}–{hi}) com base em {n} anúncios ativos do {source}. Preços por ano e avaliação independente gratuita.",
  "model.h1": "Quanto vale um {brand} {model} usado em {country}?",
  "model.lede": "Com base em {n} anúncios ativos do {source}, por um {brand} {model} usado pede-se em mediana <b>{price}</b> – não é o valor do teu carro, é o que o mercado pede hoje. Referência independente, não vinculativa.",
  "model.cap_median": "Preço mediano (pedido)",
  "model.cap_n": "{n} anúncios",
  "model.gauge": "intervalo habitual (50 % dos anúncios)",
  "model.km_med": "{km} de mediana",
  "model.gbm_eyebrow": "VALOR JUSTO ESTIMADO · MODELO",
  "model.gbm_cap": "Valor justo (mediana)",
  "model.gbm_range": "intervalo estimado",
  "model.gbm_hi": "O mercado pede em mediana {price} – no <b>terço superior</b> do intervalo justo ({band}). Há margem para negociar; não pagues a mais.",
  "model.gbm_lo": "O mercado pede em mediana {price} – no <b>terço inferior</b> do intervalo justo ({band}). Se um anúncio estiver bem abaixo, confirma estado e histórico.",
  "model.gbm_mid": "O preço pedido no mercado ({price}) está <b>dentro</b> do intervalo do valor justo estimado ({band}).",
  "model.gbm_note": "Estimativa do nosso modelo para um {brand} {model} com quilometragem e versão típicas – o estado do teu carro não entra na conta. Para um anúncio concreto: <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">avaliar anúncio</a>.",
  "model.insights_h": "O que estes números dizem sobre o {brand} {model}",
  "model.table_h": "Preço de um {brand} {model} usado por ano",
  "model.th_year": "Ano",
  "model.th_n": "Anúncios",
  "model.th_median": "Mediana (pedida)",
  "model.th_fair": "Valor justo",
  "model.th_range": "Intervalo (P25–P75)",
  "model.th_km": "km mediana",
  "model.table_star": "* Anos com poucos anúncios ativos: mediana dos anúncios dos últimos 6 meses, ativos e já terminados.",
  "model.table_thin": "Mais {n} ano(s) com anúncios a menos para um preço fiável.",
  "model.table_cta": "Tens um {brand} {model}{range}? <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">Avalia agora&nbsp;→</a>",
  "model.range_from": " de {range}",
  "model.bridge_h": "Vê o preço exato do TEU anúncio",
  "model.bridge_p": "Isto é a média do modelo. Cola o link do teu {brand} {model} no {source} e dizemos-te se esse carro está abaixo, dentro ou acima do intervalo justo.",
  "model.bridge_btn": "Avaliar anúncio&nbsp;&nbsp;→",
  "model.trust": "<b style=\"color:#16181D;\">Como lemos estes números.</b> Mediana e intervalo P25–P75 dos preços <b>pedidos</b> em {n} anúncios ativos do {source} – não são preços de venda fechados nem a avaliação do teu carro: quilometragem, estado e histórico mudam o valor real. <a href=\"{method}\" style=\"color:#177A47;font-weight:600;\">A metodologia em detalhe</a> · <a href=\"{avaliar}\" style=\"color:#177A47;font-weight:600;\">avaliar o meu anúncio</a>.",
  "model.siblings_h": "OUTROS MODELOS {brand}",
  "model.all_models": "Ver todos os modelos&nbsp;→",
  "model.faq1_q": "Quanto vale um {brand} {model} usado em {country}?",
  "model.faq1_a": "Com base em {n} anúncios ativos do {source}, por um {brand} {model} usado pede-se em mediana {price}, com um intervalo habitual de {lo} a {hi}. É o preço pedido hoje no mercado, não o valor de um carro concreto. Referência independente, não vinculativa.",
  "model.faq2_q": "A mediana de preço de um {brand} {model} é o preço de venda?",
  "model.faq2_a": "Não. Mostramos a mediana e o intervalo dos preços PEDIDOS em {n} anúncios ativos do {source}, não preços de venda fechados. O valor real depende de quilometragem, estado, versão e histórico.",
  "model.faq3_q": "Em que intervalo de preços fica um {brand} {model} usado?",
  "model.faq3_a": "Metade dos {brand} {model} anunciados no {source} fica entre {lo} e {hi} (intervalo interquartil P25–P75){range}. Fora dele ficam os 25 % mais baratos e os 25 % mais caros.",
  "model.faq3_range": ", para os anos {range}",
  "model.faq4_q": "Que quilometragem é típica num {brand} {model} à venda?",
  "model.faq4_a": "A quilometragem dos {brand} {model} anunciados é em mediana de {km}{range}. Acima disso conta com um preço abaixo da mediana; abaixo, com um preço acima.",
  "model.faq5_q": "O {brand} {model} está caro ou barato neste momento?",
  "model.faq5_a": "O preço pedido no mercado ({price}) confronta-se com um valor justo estimado de {fair} (intervalo {lo} a {hi}), calculado pelo nosso modelo para quilometragem e versão típicas. Para o teu carro concreto é preciso avaliar o anúncio.",
  "model.ds_name": "Preços de {brand} {model} usado em {country}",
  "model.ds_desc": "Análise estatística (mediana, P25–P75) de {n} anúncios ativos de {brand} {model} no {source}, por ano.",
  "model.var_asking": "Preço pedido (EUR)",
  "model.var_fair": "Valor justo estimado (EUR)",
  "json.licence": "Citação permitida com atribuição a Carsbuyer e indicação da data.",
  "json.measured_note": "Preços PEDIDOS em anúncios ativos do {source}, não preços de venda fechados.",
  "json.measured_window": "Preços PEDIDOS em anúncios do {source} dos últimos {days} dias, ativos e terminados, não preços de venda.",
  "json.gbm_note": "Estimativa do nosso modelo para a versão típica deste modelo; só é publicada quando cumpre os limites de fiabilidade descritos na metodologia.",
  "json.coverage_note": "`page` é o endereço que existe agora; se for null, `page_absent_because` diz porquê. \"merged_band\" junta anos vizinhos e nunca tem endereço próprio; \"below_year_floor\" é um ano com menos de {min} anúncios que não publicamos de propósito. \"outside_publication_wave\" é um ano com amostra suficiente num modelo que ainda não entrou na vaga de publicação - esse volta. Os números desse ano estão aqui na mesma.",
  "ins.dep_fast": "Perde valor depressa: cerca de <b>{mine} % por ano</b>, contra {mkt} % na mediana do mercado. Um exemplar dois ou três anos mais velho poupa aqui mais do que na maioria dos modelos.",
  "ins.dep_slow": "Segura bem o valor: cerca de <b>{mine} % por ano</b>, contra {mkt} % na mediana do mercado. Pagar por um ano mais recente custa menos do que noutros modelos – e revender dói menos.",
  "ins.dep_mid": "Desvaloriza ao ritmo do mercado: cerca de <b>{mine} % por ano</b> (mediana do mercado: {mkt} %).",
  "ins.spread_wide": "Os preços estão muito dispersos: metade dos anúncios cabe num intervalo de {sp} % à volta da mediana, contra {mkt} % no mercado. Aqui o estado, a quilometragem e a versão pesam mais do que o modelo – a mediana sozinha diz pouco sobre o carro à tua frente.",
  "ins.spread_tight": "Os preços estão muito juntos: metade dos anúncios cabe em {sp} % à volta da mediana, contra {mkt} % no mercado. Um anúncio bem fora deste intervalo tem quase sempre uma razão – versão rara, quilometragem extrema, ou algo por dizer.",
  "ins.km_high": "A quilometragem anunciada é alta: <b>{km}</b> de mediana contra {mkt} no mercado. Um exemplar abaixo justifica um preço acima da mediana.",
  "ins.km_low": "A quilometragem anunciada é baixa: <b>{km}</b> de mediana contra {mkt} no mercado – a mediana de preço aqui é a de carros pouco rodados.",
  "ins.fuel_mono": "O mercado deste modelo é praticamente todo {fuel}: <b>{share} % dos anúncios</b>. As outras motorizações aparecem raramente e, quando aparecem, o preço não segue esta mediana.",
  "ins.step": "O maior degrau está entre <b>{lo} e {hi}</b>: {pct} % de diferença na mediana ({plo} contra {phi}). Se o ano não for decisivo para ti, é aqui que poupas mais de uma vez.",
  "ins.gap_over": "Pede-se mais do que o nosso valor justo estimado ({fair}) aguenta – e de forma mais marcada do que é normal neste mercado. Toma a mediana como preço de partida, não como preço final.",
  "ins.gap_under": "Pede-se menos do que o nosso valor justo estimado ({fair}) – de forma mais marcada do que é normal. Sinal de muita oferta ou de procura fraca neste momento.",
  "year.title": "{brand} {model} {year} usado: preço {price} ({n} anúncios)",
  "year.title_m": "{brand} {model} {year} usado: preço {price} em {month} ({n} anúncios)",
  "year.desc": "{brand} {model} de {year} usado: preço mediano {price} ({lo}–{hi}) em {n} {sample} do {source}{km}. Avaliação independente, a {date}.",
  "year.desc_km": ", {km} de mediana",
  "year.eyebrow": "{brand} {model} · {year} · {source}",
  "year.h1": "Quanto vale um {brand} {model} de {year}?",
  "year.lede": "Nos <b>{n} {sample}</b> de {brand} {model} de {year} no {source}{active}, o preço pedido fica em mediana nos <b>{price}</b>{km}. É o que o mercado pede hoje por este ano em concreto – não é a avaliação do teu carro.",
  "year.lede_active": " ({na} ainda ativos)",
  "year.lede_km": ", com {km} de quilometragem mediana",
  "year.sample_active": "anúncios ativos",
  "year.sample_window": "anúncios dos últimos {months} meses",
  "year.sample_note": " São preços pedidos em anúncios ativos e já terminados, não preços de venda.",
  "year.cap_median": "Preço mediano (pedido) · {year}",
  "year.cap_window": " · últimos {months} meses",
  "year.cap_n": "{n} anúncios",
  "year.cap_age": " · {age} {unit}",
  "year.gauge": "intervalo habitual (50 % dos anúncios de {year})",
  "year.gbm_cap": "Valor justo estimado para {year}",
  "year.gbm_range": "Intervalo {lo} – {hi}",
  "year.measure": "Preço pedido, {brand} {model} de {year} (mediana e P25–P75)",
  "year.unit_window": "anúncios (ativos e terminados)",
  "year.step_h": "Vale a pena um ano mais recente?",
  "year.step_newer_sep": "Um <a href=\"{href}\">{brand} {model} de {ny}</a> custa em mediana {nprice}, <b>{pct} %</b> face a {year}{km}{flat}.",
  "year.step_newer_flat": " – mais recente e mesmo assim não mais caro",
  "year.step_newer_overlap": "Um <a href=\"{href}\">{brand} {model} de {ny}</a> custa em mediana {nprice} contra {price} em {year}, mas os intervalos dos dois anos sobrepõem-se ({year}: {rng}; {ny}: {nrng}){km}. Com {nn} anúncios, esta distância mede sobretudo que carros estão à venda em cada ano, não quanto vale um ano de matrícula.",
  "year.step_km_less": ", com menos {km} no conta-quilómetros",
  "year.step_km_more": ", com mais {km} no conta-quilómetros",
  "year.step_n_same": "{n} anúncios de cada lado",
  "year.step_n_diff": "{a} e {b} anúncios dos dois lados",
  "year.step_older_none": "Recuar para <a href=\"{href}\">{oy}</a> não poupa nada: a mediana desse ano fica em {oprice}, {same}{km}. Entre estes dois anos é o carro que faz o preço, não a matrícula.",
  "year.step_older_same": "tanto como {year}",
  "year.step_older_above": "acima da de {year}",
  "year.step_older_sep": "Recuar para <a href=\"{href}\">{oy}</a> poupa cerca de <b>{save} %</b> (mediana {oprice}){km}.",
  "year.step_older_overlap": "Recuar para <a href=\"{href}\">{oy}</a> baixa a mediana em <b>{save} %</b> ({oprice}){km}, mas os intervalos dos dois anos sobrepõem-se ({oy}: {orng}; {year}: {rng}): há exemplares de {oy} que custam mais do que boa parte dos de {year}.",
  "year.step_fit": "Medido em toda a série do {brand} {model} ({series}), um ano de idade vale cerca de <b>{rate} %</b>{vs}.",
  "year.step_fit_vs": ", contra {pct} % entre {year} e {ny}",
  "year.step_series": "{n} anos com amostra, de {from} a {to}",
  "year.step_share": "O ano {year} representa <b>{share} %</b> de todos os {brand} {model} anunciados ({n} de {total} anúncios){tail}.",
  "year.share_many": " – um dos anos com mais escolha",
  "year.share_few": " – pouca oferta, conta com menos margem na escolha",
  "year.table_h": "{brand} {model}: anos vizinhos",
  "year.th_range": "P25–P75",
  "year.all_years": "Ver todos os anos do {brand} {model}&nbsp;→",
  "year.nav_label": "OUTROS ANOS COM AMOSTRA SUFICIENTE",
  "year.cta_h": "Tens um {brand} {model} de {year}?",
  "year.cta_p": "Metade dos {n} anúncios de {year} fica entre {lo} e {hi}. Cola o link do teu anúncio e dizemos-te onde ele cai – com quilometragem, versão e estado incluídos.",
  "year.cta_btn": "Avaliar o meu {year}&nbsp;&nbsp;→",
  "year.links": "<a href=\"{model_url}\">Preços do {brand} {model} por ano</a> · <a href=\"{method}\">Como calculamos</a> · <a href=\"{hub}\">Todos os modelos</a>",
  "year.faq1_q": "Quanto vale um {brand} {model} de {year} em {country}?",
  "year.faq1_a": "Nos {n} {sample} de {brand} {model} de {year} no {source}, o preço pedido fica em mediana nos {price} e metade dos anúncios entre {lo} e {hi}.{note} São preços pedidos em anúncios ativos, não preços de venda fechados.",
  "year.faq2_q": "Que quilometragem é típica num {brand} {model} de {year}?",
  "year.faq2_a": "A quilometragem dos {brand} {model} de {year} anunciados é em mediana de {km}. Um exemplar bem abaixo justifica um preço acima da mediana do ano, e vice-versa.",
  "year.faq3_q": "Vale a pena um {brand} {model} de {ny} em vez de {year}?",
  "year.faq3_a_sep": "Um {brand} {model} de {ny} custa em mediana {nprice}, ou seja {pct} % face aos {price} de {year}. O acréscimo compensa se a quilometragem e o estado acompanharem; caso contrário estás a pagar pelo ano nos papéis.",
  "year.faq3_a_overlap": "Por um {brand} {model} de {ny} pedem-se em mediana {nprice} e por um de {year} {price}, mas os intervalos sobrepõem-se ({year}: {lo} a {hi}; {ny}: {nlo} a {nhi}), com {n} e {nn} anúncios ativos. Entre estes dois anos a diferença de preço vem sobretudo de que carros estão à venda – a decisão faz-se no exemplar (quilometragem, versão, estado), não no ano.{fit}",
  "year.faq3_fit": " Medido em toda a série ({n} anos com amostra), um ano de idade vale cerca de {rate} %.",
  "year.faq4_q": "Um {brand} {model} de {year} por {price} é caro?",
  "year.faq4_a": "Para o ano {year} estimamos um valor justo de {fair} (intervalo {lo} a {hi}) a partir das características típicas dos exemplares desse ano. O preço mediano pedido é de {price}. Um carro concreto pode ficar acima ou abaixo consoante quilometragem, versão e histórico.",
  "year.ds_name": "Preços de {brand} {model} de {year} em {country}",
  "year.ds_desc": "Mediana e intervalo interquartil dos preços pedidos em {n} {sample} de {brand} {model} de {year} no {source}.",
  "av.title": "Quanto vale o meu carro? Avaliação gratuita de usados",
  "av.desc": "Cola o link de um anúncio do {source} e fica a saber o preço justo do carro e quanto poupas ou pagas a mais. Avaliação independente e gratuita, sem registo.",
  "av.eyebrow": "AVALIAÇÃO INDEPENDENTE · {source}",
  "av.h1": "Quanto vale o teu carro usado?",
  "av.lede": "Cola o link de qualquer anúncio do {source} e dizemos-te o preço justo de mercado e quanto poupas – ou pagas a mais. Grátis, sem registo.",
  "av.placeholder": "Cola o link do anúncio do {source}",
  "av.btn": "Avaliar&nbsp;&nbsp;→",
  "av.note": "Estimativa indicativa · independente · não somos stand",
  "av.notfound": "Ainda não temos este anúncio na nossa base. Recolhemos a maioria dos anúncios ativos do {source}, mas não todos – confirma o link ou escolhe o modelo e o ano abaixo.",
  "av.spec_h": "Não tens anúncio? Escolhe o teu carro",
  "av.spec_model": "Modelo…",
  "av.spec_year": "Ano",
  "av.spec_btn": "Estimar&nbsp;→",
  "av.spec_note": "Estimativa pela mediana de mercado do modelo e do ano. Para o teu carro exato: cola o link do anúncio acima.",
  "av.res_cap_median": "Preço mediano (pedido)",
  "av.res_cap_range": "intervalo habitual",
  "av.res_gauge": "intervalo habitual (P25–P75)",
  "av.res_caveat_year": "Amostra insuficiente para {year} – mostramos a mediana do modelo (todos os anos).",
  "av.res_caveat_window": "Poucos anúncios ativos para este ano: mediana dos últimos {months} meses, ativos e já terminados.",
  "av.res_sell": "Vende-se em mediana em ~{days} dias no {source}.",
  "av.res_btn_year": "Preço por ano&nbsp;→",
  "av.res_btn_paste": "Tens o anúncio? Cola o link",
  "av.res_foot": "Preços PEDIDOS em anúncios ativos do {source} – estimativa indicativa, não é o valor do teu carro concreto.",
  "av.v_cap_price": "Preço pedido",
  "av.v_cap_fair": "Justo (mediana)",
  "av.v_above": "🔴 ACIMA DO MERCADO",
  "av.v_below": "🟢 ABAIXO DO MERCADO",
  "av.v_within": "🟢 PREÇO JUSTO",
  "av.v_line_above": "pagas {amount} acima do valor justo",
  "av.v_line_below": "poupas {amount} face ao valor justo",
  "av.v_line_within_pos": "poupas {amount} face à mediana",
  "av.v_line_within": "dentro do intervalo de mercado",
  "av.v_gauge": "intervalo justo de mercado",
  "av.v_sell": "Os carros deste modelo vendem-se em mediana em <b style=\"color:#16181D;\">~{days} dias</b>.",
  "av.v_open": "Ver anúncio&nbsp;&nbsp;↗",
  "av.v_model": "Preços deste modelo por ano&nbsp;→",
  "av.v_another": "Avaliar outro carro",
  "av.v_market": "Anúncios abaixo do valor&nbsp;→",
  "av.v_foot": "Estimativa a partir de anúncios comparáveis em {country} · avaliação independente, não somos o vendedor.",
  "av.v_title": "{title}: preço justo e avaliação",
  "av.v_fallback": "Viatura",
  "av.cta_h": "Vais vender o teu carro?",
  "av.cta_p": "Escolhe o modelo e o ano acima: vês quanto o mercado está a pedir antes de publicares o teu anúncio.",
  "av.cta_btn": "Escolher o meu carro&nbsp;&nbsp;→",
  "av.app_name": "Avaliação de carros usados",
  "av.app_desc": "Cola o link de um anúncio de carro usado no {source} e recebe o preço justo estimado e o desvio face ao mercado.",
  "av.feat1": "Preço justo estimado para o anúncio concreto",
  "av.feat2": "Desvio face ao preço pedido",
  "av.feat3": "Preço mediano do modelo e do ano",
  "av.faq1_q": "Quanto vale o meu carro usado em {country}?",
  "av.faq1_a": "Cola o link do anúncio no {source} e recebes o valor justo estimado para essa viatura concreta, com os seus quilómetros, ano e versão, além do preço mediano pedido pelo mesmo modelo no mercado. Sem anúncio, escolhe o modelo e o ano para veres a mediana do mercado.",
  "av.faq2_q": "A avaliação é grátis?",
  "av.faq2_a": "Sim. A avaliação de um anúncio e os preços por modelo são gratuitos e sem registo. Ninguém paga para ser melhor avaliado.",
  "av.faq3_q": "De onde vêm os valores?",
  "av.faq3_a": "De anúncios ativos de carros usados no {source}, recolhidos diariamente, de stands e de particulares. Trabalhamos com preços pedidos, com mediana e intervalo interquartil, e com um modelo estatístico para o valor justo. A metodologia completa está publicada.",
  "av.crumb": "Avaliar o meu carro",
  "car.back": "‹ Voltar ao mercado",
  "car.desc": "{title}: preço pedido, intervalo de mercado e distância da mediana, para este anúncio no {source}.",
  "car.signals_h": "O anúncio em detalhe",
  "car.sig_km": "Quilometragem",
  "car.sig_seller": "Vendedor",
  "car.sig_days": "Dias no mercado",
  "car.sig_discount": "Distância da mediana",
  "car.sig_damage": "Severidade de dano",
  "car.sig_photo": "Dano em fotos",
  "car.sig_sample": "Anúncios comparados",
  "car.ph_alt": "{title} — foto {n}",
  "car.ph_badge": "FOTO DO ANÚNCIO",
  "car.ph_prev": "Anterior",
  "car.ph_next": "Próxima",
  "car.ph_dialog": "Fotos do anúncio",
  "car.ph_close": "Fechar",
  "car.ph_zoom": "⤢ Clica para ampliar",
  "feed.region_all": "Todas as regiões",
  "feed.region_h": "Por região",
  "arch.crumb": "Arquivo datado",
  "arch.title": "Arquivo datado de preços de usados em {country}",
  "arch.desc": "Cortes semanais congelados dos preços de carros usados em {country}, por modelo e por ano. Endereços permanentes, em JSON, para citar um número com a data em que era verdade.",
  "arch.eyebrow": "ARQUIVO · {n} SEMANAS",
  "arch.h1": "Arquivo datado: os números como estavam nessa semana",
  "arch.p1": "As páginas de preço mostram o mercado de hoje, e hoje muda. Uma mediana citada na semana passada já não é a que aparece agora - o que faz a citação parecer errada quando na verdade envelheceu.",
  "arch.p2": "Por isso cada semana fica congelada aqui. Estes endereços não voltam a mudar: cita o número com a semana e a citação continua verdadeira daqui a um ano.",
  "arch.latest": "Semana mais recente: {url}",
  "arch.empty": "Ainda não há semanas arquivadas - a primeira é escrita no próximo corte semanal.",
  "arch.weeks_h": "Semanas disponíveis",
  "arch.col_week": "Semana",
  "arch.col_full": "corte completo",
  "arch.col_model": "um modelo",
  "arch.cut_h": "O que vem em cada corte",
  "arch.cut_p": "Por modelo: mediana pedida, intervalo interquartil, número de anúncios ativos e quilometragem mediana; e o mesmo por ano do carro. Os valores são <strong>preços pedidos</strong> em anúncios ativos do {source}, não preços de venda fechados - a <a href=\"{method}\">metodologia</a> explica a diferença.",
  "arch.cut_p2": "Cada resposta traz <span class=\"mono\">week</span>, <span class=\"mono\">date</span> e <span class=\"mono\">built_at</span>, para que a data da citação não dependa de quem cita.",
  "arch.note": "Valores congelados nesta semana. Não mudam: cita-os com a data.",
  "arch.ds_name": "Arquivo semanal de preços de carros usados em {country}",
  "idx.crumb": "Índice do mercado",
  "idx.title": "Índice do mercado de usados em {country}",
  "idx.desc": "Como se move o mercado de usados em {country}, semana a semana: mediana dos preços pedidos, número de anúncios ativos e quilometragem mediana, a partir do {source}.",
  "idx.eyebrow": "ÍNDICE DO MERCADO · {week}",
  "idx.h1": "O mercado, semana a semana",
  "idx.lede": "Uma página de preço mostra o estado de hoje. Esta mostra o movimento: um corte por semana, e cada um fica como estava.",
  "idx.stat_models": "modelos",
  "idx.stat_listings": "anúncios ativos",
  "idx.stat_price": "preço mediano",
  "idx.stat_km": "quilometragem mediana",
  "idx.weeks_h": "Semanas",
  "idx.col_week": "Semana",
  "idx.col_price": "preço mediano",
  "idx.col_listings": "anúncios",
  "idx.months_h": "Cortes mensais",
  "idx.gap": "Semanas em falta: {weeks}. Um intervalo fica à vista - uma linha de zeros pareceria um mercado que deixou de existir.",
  "idx.foot": "Preços pedidos em anúncios ativos do {source}, não preços de venda fechados.",
  "idx.month_h1": "O mercado em {month}",
  "idx.month_desc": "Corte mensal do mercado de usados em {country}: {month}.",
  "idx.back": "‹ Voltar ao índice",
  "feed.title": "Carros usados abaixo do valor de mercado em {country} ({source})",
  "feed.desc": "Carros usados no {source} abaixo do preço justo de mercado, com a poupança face à mediana, o tipo de vendedor e a região. Avaliação independente, atualizada várias vezes por dia.",
  "feed.h1": "Carros usados abaixo do valor de mercado",
  "feed.sub": "{country} · {n} anúncios que valem mais do que custam",
  "feed.sub_one": "{country} · 1 anúncio que vale mais do que custa",
  "feed.empty_title": "Neste momento não há anúncios abaixo do valor",
  "feed.empty_p": "Agora mesmo nenhum anúncio está abaixo do preço justo – a lista renova-se ao longo do dia. Até lá: cola o link de qualquer anúncio em «Avaliar».",
  "feed.saving": "poupas {amount}",
  "feed.fair": "justo {price}",
  "feed.open": "Ver anúncio&nbsp;&nbsp;↗",
  "feed.days": "{d} dias online",
  "feed.day_one": "1 dia online",
  "feed.models_h": "PREÇO DE MERCADO DOS MODELOS COM ANÚNCIOS ABAIXO DO VALOR",
  "feed.chip": "Mediana {price}",
  "feed.chip_count": " · {n} anúncios",
  "feed.prov": "Anúncios ativos recolhidos até {date} · Fonte: {source}",
  "feed.crumb": "Anúncios abaixo do valor",
  "feed.seller_unknown": "Vendedor desconhecido",
  "method.title": "Metodologia: como calculamos os preços",
  "method.desc": "De onde vêm os dados, o que significam a mediana e o intervalo P25–P75, quando publicamos um valor justo estimado e quando o retiramos. A metodologia completa da Carsbuyer para {country}.",
  "method.h1": "Como calculamos os preços",
  "method.intro": "Sem caixa preta: aqui está de onde vêm os números, o que cada um mede, e em que casos preferimos não mostrar nada a mostrar um valor fraco.",
  "method.s1_h": "1. De onde vêm os dados",
  "method.s1_p": "Recolhemos diariamente os anúncios de carros usados no <b>{source}</b> e guardamos o histórico de cada um: preço, alterações de preço, e o dia em que desaparece. <b>Stands e particulares</b> estão ambos incluídos – o tipo de vendedor está em cada anúncio que mostramos. Na conta entram apenas anúncios <b>ativos</b> no momento do cálculo{today}. Não compramos nem vendemos carros, não somos stand e não recebemos de nenhum vendedor.",
  "method.s1_today": "; hoje são {listings} anúncios em {models} modelos",
  "method.s2_h": "2. O que é aqui um «preço»",
  "method.s2_p": "É o <b>preço pedido</b> num anúncio ativo – não o preço a que o carro foi vendido. Ninguém publica preços de transação, e inventá-los seria pior do que dizer o que temos. Preços pedidos e preços de venda não são a mesma coisa: a diferença costuma ser a margem de negociação, e ela não é igual em stands e em particulares.",
  "method.s3_h": "3. Mediana e intervalo, nunca um número sozinho",
  "method.s3_p": "Para cada modelo mostramos a <b>mediana</b> (o valor que divide os anúncios ao meio) e o <b>intervalo interquartil P25–P75</b>, onde cabe metade dos anúncios. Mediana e não média, porque um único carro de coleção ou um anúncio com preço simbólico destrói uma média e não mexe numa mediana. O intervalo vai sempre junto: uma mediana sem dispersão finge uma precisão que não existe.",
  "method.s4_h": "4. Quando é que uma página existe",
  "method.s4_p": "Um número só é publicado quando a amostra por trás dele significa alguma coisa:",
  "method.s4_li1": "<b>20 anúncios ativos</b> – mínimo para um modelo <b>ganhar</b> página. Uma vez publicada, mantém-se enquanto houver pelo menos <b>14</b>: o stock de um modelo oscila de dia para dia, e um endereço que morre e ressuscita ao sabor de um anúncio a mais ou a menos é pior do que publicar 14 e dizer 14. O número de anúncios por trás de cada mediana está sempre à vista.",
  "method.s4_li2": "<b>5 anúncios</b> – mínimo para uma linha por ano na tabela. Anos mais finos são juntados em intervalos de dois ou mais anos, ou omitidos e contados por baixo da tabela.",
  "method.s4_li3": "<b>{min} anúncios</b> – mínimo para um ano ganhar <b>página própria</b>. Abaixo disso, um único anúncio fora do normal move a mediana mais do que a diferença entre anos que estaríamos a afirmar.",
  "method.s5_h": "5. O «valor justo estimado»",
  "method.s5_p1": "Além dos preços pedidos, treinamos um modelo estatístico – <i>gradient boosting</i>, uma soma de muitas árvores de decisão em que cada uma corrige o erro da anterior – sobre todos os anúncios com preço que recolhemos, incluindo os que já saíram do mercado. Lê marca, modelo, ano, quilometragem, cilindrada, potência, combustível, caixa, versão e região, e devolve um valor com uma banda à volta, nunca um número seco. Nas páginas de modelo, esse valor é a <b>mediana das estimativas dos anúncios reais</b> daquele modelo – não a estimativa de um carro-tipo inventado.",
  "method.s5_p2": "Duas regras não são aprendidas, são impostas: <b>mais um ano de idade nunca aumenta o valor</b> e <b>mais quilómetros nunca o aumentam</b>, tudo o resto igual. O modelo aprende sobre o <b>logaritmo</b> do preço, para que o erro conte em percentagem: enganar-se em 1.000 € num carro de 3.000 € não é o mesmo que enganar-se em 1.000 € num de 30.000 €.",
  "method.s5_p3": "Não publicamos sempre a estimativa. Ela é <b>retirada</b> quando:",
  "method.s5_li1": "o preço fica abaixo de <b>5.000 €</b> – no fundo do mercado o modelo sobrestima sistematicamente;",
  "method.s5_li2": "o preço passa de <b>45.000 €</b> – no topo o modelo satura e carros muito diferentes colapsam no mesmo valor;",
  "method.s5_li3": "a estimativa afasta-se demasiado dos anúncios reais (fora de 0,70x a 1,40x da mediana pedida, ou fora do contexto do intervalo P25–P75);",
  "method.s5_li4": "faltam características nos anúncios para o modelo distinguir versões.",
  "method.s5_p4": "Nesses casos a página mostra só os preços pedidos. Preferimos uma página com menos números a uma página com um número errado. O que o modelo não vê: embraiagem, histórico de manutenção, danos de acidente, pneus. <b>Dois carros com a mesma ficha recebem a mesma estimativa, mesmo que um precise de caixa nova.</b> Por isso a estimativa é um ponto de partida para negociar – nunca a avaliação de uma viatura concreta.",
  "method.s6_h": "6. O que isto não faz",
  "method.s6_li1": "Não avalia <b>o teu</b> carro. A mediana de um modelo não conhece o teu histórico, a tua versão nem o estado da tua embraiagem. Para o carro concreto: <a href=\"{avaliar}\">avaliar anúncio</a>.",
  "method.s6_li2": "Não cobre carros vendidos fora do {source} (stands com stock próprio, grupos fechados, leilões).",
  "method.s6_li3": "Não é aconselhamento financeiro nem uma avaliação para efeitos legais ou de seguro.",
  "method.lic_h": "7. Reutilização e atribuição",
  "method.lic_p": "Os números destas páginas são estatísticas nossas, calculadas a partir de anúncios públicos do {source}. <b>Podes citá-los e reutilizá-los</b>, desde que indiques a fonte Carsbuyer e a data da recolha: a mediana de um modelo muda com o tempo, e uma citação sem data deixa de ser verificável. Cada página de modelo devolve o mesmo conteúdo em JSON se acrescentares <b>.json</b> ao endereço.",
  "method.crumb": "Metodologia",
  "method.headline": "Como calculamos os preços de carros usados em {country}",
  "method.links": "<a href=\"{about}\">Quem faz isto</a> · <a href=\"{hub}\">Preços por modelo</a>",
  "about.title": "Quem somos – avaliação independente de usados",
  "about.desc": "Projeto independente que mede o mercado de usados em {country} a partir de anúncios ativos do {source}: {models} modelos, metodologia publicada, sem ligação a stands.",
  "about.h1": "Quem faz isto, e porquê",
  "about.p1": "A Carsbuyer é um projeto independente que mede o mercado de carros usados em {country} a partir dos anúncios que estão mesmo à venda. Começou com uma pergunta simples a que ninguém respondia com números: <i>quanto vale mesmo este carro?</i>",
  "about.h2a": "Independentes de quem?",
  "about.p2": "Não somos stand e não representamos nenhum vendedor. Não temos carros para colocar e por isso não temos razão para inflacionar ou esmagar um modelo. Os números que publicamos são os mesmos que usamos nas nossas decisões – se estivessem enviesados, seríamos os primeiros a pagar por isso.",
  "about.h2b": "Como nos financiamos",
  "about.p3": "As avaliações e os preços por modelo são gratuitos e vão continuar a sê-lo: sem registo, sem conta. Não vendemos dados, não temos publicidade paga por marcas e não aceitamos dinheiro para mudar uma avaliação. Se um dia houver publicidade nas páginas de preços, estará assinalada como tal.",
  "about.h2c": "O que temos hoje",
  "about.li1": "<b>{models}</b> modelos com amostra suficiente para publicar preços{listings}.",
  "about.li1_listings": ", mais de {listings} anúncios ativos",
  "about.li2": "Preço mediano por modelo e <b>por ano</b>, sempre com o intervalo onde cabe metade dos anúncios.",
  "about.li3": "Um valor justo estimado por um modelo estatístico – publicado apenas onde cumpre os nossos limites de fiabilidade.",
  "about.h2d": "Podes usar os nossos números",
  "about.p4": "Com atribuição a Carsbuyer e data – os valores mudam todos os dias. Cada página de modelo tem uma <b>versão JSON</b>, ligada no cabeçalho da página. A <a href=\"{method}\">metodologia</a> completa está publicada, tal como o tamanho de cada amostra e a data de recolha em cada página.",
  "about.crumb": "Quem somos",
  "about.org_desc": "Avaliação independente de carros usados em {country} a partir de anúncios ativos do {source}.",
  "about.links": "<a href=\"{method}\">Metodologia</a> · <a href=\"{hub}\">Preços por modelo</a> · <a href=\"{avaliar}\">Avaliar um carro</a>",
  "priv.title": "Privacidade",
  "priv.desc": "O que a Carsbuyer guarda: sem cookies próprios, estatísticas anónimas só com consentimento, sem contas. Os anúncios são dados públicos do {source}.",
  "priv.h1": "Privacidade",
  "priv.intro": "Esta página descreve exatamente o que a Carsbuyer guarda. Está escrita a partir do código do site, não de um modelo genérico.",
  "priv.h_always": "O que guardamos sempre",
  "priv.p_always": "Nada. O site não põe cookies próprios, não tem contas nem sessão iniciada, e a tua navegação não deixa aqui nenhum identificador teu.",
  "priv.h_consent": "O que guardamos só com o teu consentimento",
  "priv.p_consent": "Estatísticas de utilização anónimas através do Google Analytics: que páginas são vistas e por que caminho. Até aceitares, o Google Analytics corre em Consent Mode sem cookies e sem identificadores – recolhe apenas contagens agregadas. Podes recusar no aviso no fundo da página, e recusar é tão simples como aceitar.",
  "priv.h_listings": "Anúncios de viaturas",
  "priv.p_listings": "Os anúncios mostrados são públicos e vêm do {source}. Não pertencem à Carsbuyer e não contêm dados teus. O link do anúncio leva diretamente ao anúncio do vendedor.",
  "priv.h_rights": "Os teus direitos",
  "priv.p_rights": "Como não guardamos nada sobre ti, não há nada para apagar ou entregar. Perguntas sobre esta página respondem-se pelo endereço indicado em <a href=\"{about}\">Quem somos</a>.",
  "priv.crumb": "Privacidade",
  "switch.label": "Idioma",
  "llms.tagline": "Avaliação independente de carros usados em {country}. Preços medianos e intervalos calculados a partir de anúncios ativos do {source}, recolhidos e atualizados diariamente por nós.",
  "llms.what_h": "O que estes números são",
  "llms.what_asking": "Preços **pedidos** em anúncios ativos, não preços de venda fechados.",
  "llms.what_range": "Mediana e intervalo interquartil (P25-P75) por modelo e por ano.",
  "llms.coverage": "Cobertura: {n} modelos.",
  "llms.updated": "Dados atualizados a {date}.",
  "llms.attr_h": "Atribuição",
  "llms.attr": "Os números podem ser citados com atribuição a Carsbuyer ({base}) e indicação da data, porque mudam diariamente.",
  "llms.pages_h": "Páginas",
  "llms.top_h": "Modelos com mais dados",
  "llms.top_row": "mediana {price}, {n} anúncios ativos",
  "llms.json_h": "Os mesmos dados em JSON",
  "llms.other_h": "Outros mercados",
  "llms.other_full": "Visão completa de todos os mercados",
};

const UUID_AT_THE_END = /([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\/*$/i;

export const PLATFORMS = {
  as24_de: { country: "de", name: "AutoScout24", host: "autoscout24.de", advert: "/angebote/", id: UUID_AT_THE_END, weekly: "autoscout24" },
  as24_fr: { country: "fr", name: "AutoScout24", host: "autoscout24.fr", advert: "/offres/", id: UUID_AT_THE_END },
  as24_it: { country: "it", name: "AutoScout24", host: "autoscout24.it", advert: "/annunci/", id: UUID_AT_THE_END },
  ka_de: { country: "de", name: "Kleinanzeigen", host: "kleinanzeigen.de", id: /\/(\d{8,})(?:-\d+-\d+)?\/*$/ },
  pv_fr: { country: "fr", name: "ParuVendu", host: "paruvendu.fr", id: /\/(\d{8,})[0-9a-z]*\/*$/i },
};

export const LOCALES = {
  pt: {
    code: "pt", country: "PT", lang: "pt-PT", ogLocale: "pt_PT", countryName: "Portugal",
    prefix: "/pt", flag: "🇵🇹", name: "Português", collate: "pt",
    source: { name: "OLX", any: "OLX", main: "OLX" },
    routes: ROUTES.pt, strings: STRINGS_PT,
  },
  de: {
    code: "de", country: "DE", lang: "de-DE", ogLocale: "de_DE", countryName: "Deutschland",
    prefix: "/de", flag: "🇩🇪", name: "Deutsch", collate: "de",
    source: { name: "AutoScout24", any: "AutoScout24", main: "AutoScout24" },
    routes: ROUTES.de, strings: STRINGS_DE,
  },
  fr: {
    code: "fr", country: "FR", lang: "fr-FR", ogLocale: "fr_FR", countryName: "France",
    prefix: "/fr", flag: "🇫🇷", name: "Français", collate: "fr",
    source: { name: "AutoScout24", any: "AutoScout24", main: "AutoScout24" },
    routes: ROUTES.fr, strings: STRINGS_FR,
  },
  it: {
    code: "it", country: "IT", lang: "it-IT", ogLocale: "it_IT", countryName: "Italia",
    prefix: "/it", flag: "🇮🇹", name: "Italiano", collate: "it",
    source: { name: "AutoScout24", any: "AutoScout24", main: "AutoScout24" },
    routes: ROUTES.it, strings: STRINGS_IT,
  },
};

export const INTL_CODES = Object.keys(LOCALES).filter(c => c !== "pt");

export const KEYS = Object.keys(STRINGS_DE);

export function missingKeys() {
  const out = {};
  for (const [code, l] of Object.entries(LOCALES)) {
    const have = new Set(Object.keys(l.strings));
    const missing = KEYS.filter(k => !have.has(k));
    const extra = [...have].filter(k => !KEYS.includes(k));
    if (missing.length || extra.length) out[code] = { missing, extra };
  }
  return out;
}

const KEY_SET = new Set(KEYS);

export function registerStrings(code, dict) {
  const l = resolve(code);
  const entries = Object.entries(dict || {});
  for (const [key, value] of entries) {
    if (Object.prototype.hasOwnProperty.call(l.strings, key)) {
      throw new Error(`i18n: string key "${key}" already registered for locale ${l.code}`);
    }
    if (typeof value !== "string") {
      throw new Error(`i18n: string key "${key}" for locale ${l.code} is not a string`);
    }
  }
  for (const [key, value] of entries) {
    l.strings[key] = value;
    if (!KEY_SET.has(key)) {
      KEY_SET.add(key);
      KEYS.push(key);
    }
  }
}

export function registerRoutes(code, routes) {
  const l = resolve(code);
  const entries = Object.entries(routes || {});
  const taken = new Map(Object.entries(l.routes).map(([k, v]) => [v, k]));
  for (const [key, seg] of entries) {
    if (Object.prototype.hasOwnProperty.call(l.routes, key)) {
      throw new Error(`i18n: route key "${key}" already registered for locale ${l.code}`);
    }
    if (typeof seg !== "string" || !seg || seg.includes("/")) {
      throw new Error(`i18n: route "${key}" for locale ${l.code} must be one path segment`);
    }
    if (taken.has(seg)) {
      throw new Error(`i18n: segment "${seg}" for locale ${l.code} is already route "${taken.get(seg)}"`);
    }
    taken.set(seg, key);
  }
  for (const [key, seg] of entries) l.routes[key] = seg;
}

const NAV_EXTRA = [];

export function registerNav(entries) {
  for (const e of entries || []) {
    if (!e || typeof e.routeKey !== "string" || typeof e.labelKey !== "string") {
      throw new Error("i18n: a nav entry needs both routeKey and labelKey");
    }
    if (NAV_EXTRA.some(x => x.routeKey === e.routeKey)) {
      throw new Error(`i18n: nav entry for route "${e.routeKey}" is already registered`);
    }
    NAV_EXTRA.push({ routeKey: e.routeKey, labelKey: e.labelKey });
  }
}

const NAV_LIVE = new Map();

export function setNavLive(code, declared, live) {
  NAV_LIVE.set(code, {
    declared: new Set(declared || []),
    live: new Set(live || []),
  });
}

export function navLive(code) {
  return NAV_LIVE.get(code) || null;
}

export function navExtras(loc) {
  const l = resolve(loc);
  const gate = NAV_LIVE.get(l.code);
  return NAV_EXTRA.filter(e => {
    if (typeof l.routes[e.routeKey] !== "string") return false;
    if (typeof l.strings[e.labelKey] !== "string") return false;
    if (gate && gate.declared.has(e.routeKey) && !gate.live.has(e.routeKey)) return false;
    return true;
  });
}

const INTL_PAGE_MODULES = [];

export function registerIntlPageModule(mod) {
  if (!mod || typeof mod.id !== "string" || !mod.id) {
    throw new Error("intl page module: id is required");
  }
  if (INTL_PAGE_MODULES.some(m => m.id === mod.id)) {
    throw new Error(`intl page module "${mod.id}" is already registered`);
  }
  if (!Array.isArray(mod.routes)) {
    throw new Error(`intl page module "${mod.id}": routes must be an array`);
  }
  for (const r of mod.routes) {
    if (!r || typeof r.routeKey !== "string" || typeof r.match !== "function" || typeof r.handle !== "function") {
      throw new Error(`intl page module "${mod.id}": each route needs routeKey, match() and handle()`);
    }
  }
  INTL_PAGE_MODULES.push(mod);
}

export function intlPageModules() {
  return INTL_PAGE_MODULES;
}

const ALT_ROUTES = {
  landing: "bare", hub: "bare", avaliar: "bare", mercado: "bare",
  metodologia: "bare", sobre: "bare", privacidade: "bare", model: "model",
};

function splitRoute(l, pathname) {
  let rest = String(pathname || "").split("?")[0].split("#")[0];
  if (l.prefix) {
    if (rest === l.prefix) rest = "";
    else if (rest.startsWith(`${l.prefix}/`)) rest = rest.slice(l.prefix.length);
    else return null;
  }
  if (rest === "" || rest === "/") return { route: "landing", tail: [] };
  if (!rest.startsWith("/")) return null;
  const parts = rest.slice(1).split("/");
  if (parts.some(p => p === "")) return null;
  for (const [key, seg] of Object.entries(l.routes)) {
    if (seg === parts[0]) return { route: key, tail: parts.slice(1) };
  }
  return null;
}

function buildRoute(l, route, tail) {
  if (route === "landing") return l.prefix || "/";
  const seg = l.routes[route];
  if (typeof seg !== "string" || !seg) return null;
  return `${l.prefix}/${seg}${tail.length ? `/${tail.join("/")}` : ""}`;
}

let SLUG_MARKETS = null;

export function setSlugMarkets(sets) {
  SLUG_MARKETS = sets && Object.keys(sets).length ? sets : null;
}

function marketHasModel(code, slug) {
  const known = SLUG_MARKETS && SLUG_MARKETS[code];
  return known ? known.has(slug) : false;
}

export function alternatePaths(loc, pathname) {
  if (!LIVE.size) return [];
  const l = resolve(loc);
  const parsed = splitRoute(l, pathname);
  if (!parsed) return [];
  const shape = ALT_ROUTES[parsed.route];
  if (!shape) return [];
  if (shape === "bare" && parsed.tail.length) return [];
  if (shape === "model" && parsed.tail.length !== 1) return [];
  const out = [];
  for (const cand of [LOCALES.pt, ...liveLocales()]) {
    if (shape === "model" && !marketHasModel(cand.code, parsed.tail[0])) continue;
    const path = buildRoute(cand, parsed.route, parsed.tail);
    if (path) out.push({ code: cand.code, lang: cand.lang, path });
  }
  return out.length > 1 ? out : [];
}

function resolve(loc) {
  const l = typeof loc === "string" ? LOCALES[loc] : loc;
  if (!l || !l.code) throw new Error(`unknown locale: ${String(loc)}`);
  return l;
}

export function t(loc, key, vars = null) {
  const l = resolve(loc);
  const s = l.strings[key];
  if (typeof s !== "string") throw new Error(`i18n: missing key "${key}" for locale ${l.code}`);
  if (!vars) return s;
  return s.replace(/\{([a-z_]+)\}/g, (m, k) => {
    if (!Object.prototype.hasOwnProperty.call(vars, k)) return m;
    const v = vars[k];
    return v == null ? "" : String(v);
  });
}

export function href(loc, route, ...segments) {
  const l = resolve(loc);
  if (route === "landing") return l.prefix || "/";
  const seg = l.routes[route];
  if (!seg) throw new Error(`i18n: unknown route "${route}"`);
  const tail = segments.filter(s => s != null && s !== "").map(s => encodeURIComponent(String(s)));
  return `${l.prefix}/${seg}${tail.length ? "/" + tail.join("/") : ""}`;
}

export function labelL(loc, s) {
  const l = resolve(loc);
  if (s == null) return "";
  const map = LABELS[l.code] || {};
  return Object.prototype.hasOwnProperty.call(map, s) ? map[s] : String(s);
}

function groupThousands(n, sep) {
  const s = Math.abs(Math.round(n)).toString().replace(/\B(?=(\d{3})+(?!\d))/g, sep);
  return (n < 0 ? "-" : "") + s;
}

export function fmtNumL(loc, n) {
  const l = resolve(loc);
  if (n == null || !isFinite(n)) return "—";
  if (l.code === "pt") return fmtNum(n);
  return groupThousands(n, l.code === "fr" ? NNBSP : ".");
}

export function fmtEurL(loc, n) {
  const l = resolve(loc);
  if (n == null || !isFinite(n)) return "—";
  if (l.code === "pt") return fmtEur(n);
  return `${fmtNumL(l, n)}${NNBSP}€`;
}

export function fmtKmL(loc, n) {
  const l = resolve(loc);
  if (n == null || !isFinite(n)) return "—";
  if (l.code === "pt") return fmtKm(n);
  return `${fmtNumL(l, n)} km`;
}

export function fmtPctL(loc, p, digits = 0) {
  const l = resolve(loc);
  if (p == null || !isFinite(p)) return "—";
  let v = (p * 100).toFixed(digits);
  if (l.code !== "pt" && digits > 0) v = v.replace(".", ",");
  if (l.code === "de" || l.code === "fr") return `${v}${NNBSP}%`;
  return `${v}%`;
}

export function fmtDateL(loc, iso) {
  const l = resolve(loc);
  const m = (typeof iso === "string") ? iso.match(/^(\d{4})-(\d{2})-(\d{2})/) : null;
  if (!m) return "";
  const mon = MONTHS[l.code][+m[2] - 1];
  if (!mon) return "";
  const d = +m[3];
  if (l.code === "de") return `${d}. ${mon} ${m[1]}`;
  return `${d} ${mon} ${m[1]}`;
}

export function monthTagL(loc, iso) {
  const l = resolve(loc);
  const m = /^(\d{4})-(\d{2})/.exec(iso || "");
  if (!m || +m[2] < 1 || +m[2] > 12) return "";
  const mon = MONTHS[l.code][+m[2] - 1];
  return l.code === "pt" ? `${mon}/${m[1]}` : `${mon} ${m[1]}`;
}

export function localeForPath(pathname, enabled) {
  const m = /^\/([a-z]{2})(\/.*)?$/.exec(pathname || "");
  if (!m) return null;
  const code = m[1];
  if (code === "pt" || !LOCALES[code] || !enabled || !enabled.has(code)) return null;
  return { loc: LOCALES[code], rest: m[2] || "" };
}

let LIVE = new Set();

export function setIntlLocales(csv) {
  const out = new Set();
  for (const raw of String(csv || "").split(",")) {
    const code = raw.trim().toLowerCase();
    if (code && code !== "pt" && LOCALES[code]) out.add(code);
  }
  LIVE = out;
}

export function intlLocales() {
  return LIVE;
}

export function liveLocales() {
  return INTL_CODES.filter(c => LIVE.has(c)).map(c => LOCALES[c]);
}

export function consentBannerL(loc, enabled) {
  if (!enabled) return "";
  const l = resolve(loc);
  return `<div id="fc-consent" hidden class="fc-consent">
  <div class="fc-consent-text">${t(l, "consent.text")} <a href="${href(l, "privacidade")}">${t(l, "consent.link")}</a></div>
  <div class="fc-consent-btns">
    <button type="button" data-consent="denied" class="fc-consent-no">${t(l, "consent.no")}</button>
    <button type="button" data-consent="granted" class="fc-consent-yes">${t(l, "consent.yes")}</button>
  </div>
</div>
<script>(function(){var box=document.getElementById('fc-consent');if(!box)return;
var saved=null;try{saved=localStorage.getItem('fc_consent');}catch(e){}
if(saved===null)box.hidden=false;
box.addEventListener('click',function(ev){var b=ev.target.closest('[data-consent]');if(!b)return;
var v=b.getAttribute('data-consent');try{localStorage.setItem('fc_consent',v);}catch(e){}
if(window.fcUpdateAnalyticsConsent)window.fcUpdateAnalyticsConsent(v);
box.hidden=true;});})();</script>`;
}

const GEO_MARKET = { PT: "pt", DE: "de", FR: "fr", IT: "it" };

function geoTarget(cand, from, pathname) {
  const parsed = pathname ? splitRoute(from, pathname) : null;
  if (parsed && ALT_ROUTES[parsed.route] === "bare" && !parsed.tail.length) {
    const p = buildRoute(cand, parsed.route, []);
    if (p) return p;
  }
  return cand.prefix || "/";
}

export function geoBannerL(loc, pathname) {
  const from = loc ? resolve(loc) : LOCALES.pt;
  const map = {};
  for (const [cc, code] of Object.entries(GEO_MARKET)) {
    if (code === from.code) continue;
    if (code !== "pt" && !LIVE.has(code)) continue;
    const cand = LOCALES[code];
    map[cc] = {
      h: geoTarget(cand, from, pathname), k: cand.code, l: cand.lang,
      t: t(cand, "geo.hint"), c: t(cand, "geo.cta"), x: t(cand, "geo.close"),
    };
  }
  if (!Object.keys(map).length) return "";
  return `<div id="fc-geo" hidden class="fc-geo"></div>
<script type="application/json" id="fc-geo-map">${JSON.stringify(map).replace(/</g, "\\u003c")}</script>
<script>(function(){var box=document.getElementById('fc-geo'),src=document.getElementById('fc-geo-map');
if(!box||!src)return;
var map;try{map=JSON.parse(src.textContent);}catch(e){return;}
try{if(localStorage.getItem('fc_geo')==='off')return;}catch(e){}
fetch('/geo',{cache:'no-store'}).then(function(r){return r.ok?r.json():null;}).then(function(g){
var e=g&&g.c&&map[g.c];if(!e)return;
box.lang=e.l;
var s=document.createElement('span');s.className='fc-geo-text';s.textContent=e.t;
var a=document.createElement('a');a.className='fc-geo-go';a.href=e.h;a.hreflang=e.l;a.textContent=e.c;
a.addEventListener('click',function(){if(typeof gtag==='function')gtag('event','geo_switch',{to:e.k});});
var b=document.createElement('button');b.type='button';b.className='fc-geo-x';b.textContent='×';
b.setAttribute('aria-label',e.x);
b.addEventListener('click',function(){try{localStorage.setItem('fc_geo','off');}catch(err){}box.hidden=true;});
box.appendChild(s);box.appendChild(a);box.appendChild(b);box.hidden=false;}).catch(function(){});})();</script>`;
}

export function languageSwitcher(current) {
  const live = liveLocales();
  if (!live.length) return "";
  const cur = current ? resolve(current).code : "pt";
  const item = l => {
    const label = `${l.flag}&nbsp;${l.name}`;
    return l.code === cur
      ? `<span aria-current="page" style="color:#16181D;">${label}</span>`
      : `<a href="${l.prefix || "/"}" hreflang="${l.lang}" style="color:#5B606B;">${label}</a>`;
  };
  return `<span class="mono" lang="${escapeAttr(LOCALES[cur].lang)}">${[LOCALES.pt, ...live].map(item).join("&nbsp;· ")}</span>`;
}

function escapeAttr(s) {
  return String(s).replace(/"/g, "&quot;");
}

function joined(names, word) {
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} ${word} ${names[names.length - 1]}`;
}

export function setMarketSources(code, sources) {
  const l = LOCALES[code];
  if (!l || code === "pt") return;
  const own = (Array.isArray(sources) ? sources : []).filter(k => PLATFORMS[k] && PLATFORMS[k].country === code);
  const names = (own.length ? own : [`as24_${code}`]).map(k => PLATFORMS[k].name);
  l.source = {
    name: joined(names, l.strings["common.and"]),
    any: joined(names, l.strings["common.or"]),
    main: PLATFORMS[`as24_${code}`].name,
  };
}

export function platformOf(loc, olxId) {
  return PLATFORMS[String(olxId || "").split(":")[0]] || PLATFORMS[`as24_${resolve(loc).code}`];
}

export function listingKeys(key) {
  const [source, id] = key.split(":");
  const weekly = PLATFORMS[source] && PLATFORMS[source].weekly;
  return weekly ? [key, `${weekly}:${id}`] : [key];
}

export function valuationKey(loc, id) {
  const l = resolve(loc);
  return `as24_${l.code}:${id}`;
}

export function parseListing(loc, q) {
  const code = resolve(loc).code;
  const text = String(q || "").trim();
  if (!text) return null;
  if (text.includes("/")) {
    let url;
    try { url = new URL(/^https?:\/\//i.test(text) ? text : `https://${text}`); } catch (_) { return null; }
    for (const [source, p] of Object.entries(PLATFORMS)) {
      if (p.country !== code || !`.${url.hostname}`.endsWith(`.${p.host}`)) continue;
      const found = p.id.exec(url.pathname);
      return found ? { key: `${source}:${found[1].toLowerCase()}`, url: url.href } : null;
    }
    const uuid = UUID_AT_THE_END.exec(url.pathname);
    return uuid ? { key: valuationKey(loc, uuid[1].toLowerCase()), url: null } : null;
  }
  const numbered = Object.keys(PLATFORMS).find(k => PLATFORMS[k].country === code && !PLATFORMS[k].advert);
  if (numbered && /^\d{8,}$/.test(text)) return { key: `${numbered}:${text}`, url: null };
  if (!/^[a-z0-9][a-z0-9-]{3,60}$/i.test(text)) return null;
  const id = text.toLowerCase();
  const own = PLATFORMS[`as24_${code}`];
  return { key: valuationKey(loc, id), url: `https://www.${own.host}${own.advert}${encodeURIComponent(id)}` };
}
