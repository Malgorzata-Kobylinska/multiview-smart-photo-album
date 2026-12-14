"""MultiView: One Event, Many Eyes. Offline single-album inference.
Training also uses CatBoost (github.com/catboost/catboost, Apache-2.0).
Original code. NumPy (numpy.org) and pandas (pandas.pydata.org), BSD-3-Clause.
Tree weights trained with LightGBM (github.com/microsoft/LightGBM, MIT)
on the Huawei Poland TechArena 2026 training albums. Includes a public Apache-2.0 MiniLM encoder for event categorization.
"""
from collections import Counter
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "pipeline_data"
WORD = re.compile(r"[^\W_]+")
TAG = re.compile(r"<[^>]*>")
VARIANT = re.compile(r"^(?:(?:another|second|third|closer|wider|tilted|blurred|cropped|side|vertical|horizontal|detail|wide|close)(?: shot| view| angle)? of )+")
QUALITY = "blur focus tilt crop sharp wide clear zoom angle close smil laugh group portrait frame light shadow camera center centre foreground background motion reflect held behind edge slight best sign screen".split()


def extract(album):
    ts = pd.to_datetime(album.timestamp, utc=True, errors="coerce", format="mixed")
    seconds = (ts - pd.Timestamp("2000-01-01",tz="UTC")).dt.total_seconds().to_numpy()
    order = np.argsort(seconds,kind="stable")
    gap = np.nan_to_num(np.diff(seconds[order],prepend=np.nan),nan=86400)
    cols = ["Caption","Labels","POI_cat","AOI_cat","POI","AOI"]
    docs, records = [], []
    rows = album.iloc[order].reindex(columns=cols).fillna("").astype(str)
    for raw,label,poi_cat,aoi_cat,poi,aoi in rows.itertuples(index=False,name=None):
        try:
            cap = json.loads(raw)
        except ValueError:
            cap = {}
        cap = cap if isinstance(cap,dict) else {}
        scene = cap.get("<SCENE>",{})
        location = str(scene.get("location","")).lower() if isinstance(scene,dict) else ""
        title = str(cap.get("<TITLE>","")).lower()
        gist = TAG.sub(" ",str(cap.get("<GIST>",raw)).lower())
        entity = str(cap.get("<MAIN_ENTITY>","")).lower()
        rest = str(cap.get("<REST_ENTITY>","")).lower()
        doc = {"label="+label:3., "poi="+poi_cat:5., "aoi="+aoi_cat:2.,
               "scene="+location:4., "combo="+poi_cat+"/"+label:2.}
        for prefix,value,weight in (("t",title,1.5),("s",location,2.),("v",poi+" "+aoi,1.3),
                                    ("e",entity,.7),("r",rest,.6),("w",gist,1.)):
            for token in WORD.findall(value.lower()):
                doc[prefix+":"+token] = weight
        words = WORD.findall(gist)
        for left,right in zip(words,words[1:]):
            doc["b:"+left+" "+right] = .7
        docs.append(doc)
        records.append((title,gist,entity,rest,location,label,poi))
    return order,gap,docs,records


def groups(boundary):
    return np.split(np.arange(len(boundary)),np.flatnonzero(boundary[1:])+1)


def pool_terms(docs,rows,vocab):
    counts = Counter()
    for i in rows:
        counts.update(docs[i].keys())
    pairs = [(vocab[s],count) for s,count in counts.items() if s in vocab]
    if not pairs:
        return np.array([],dtype=int),np.array([])
    idx,n = zip(*pairs)
    return np.array(idx),np.sqrt(np.array(n)/len(rows))


STORY_CUES = (
    ("Dance Activity", r"\b(?:flamenco|tablao|choreograph\w*|pirouett\w*|ballet|dance rehearsal|dance class)\b", 2.7),
    ("Concert / Live Show", r"\b(?:fiddle|bodhr[a\u00e1]n|concertina|duet|encore|soundcheck|lead singer|live band|microphone|guitar solo|jazz trio)\b", 2.0),
    ("Wedding Ceremony", r"\b(?:bride|groom|wedding|bridesmaid\w*|exchanging vows)\b", 2.0),
    ("Swimming", r"\b(?:swim cap|swimming cap|doing lengths|swimming lanes|front crawl|breaststroke|lap pool)\b", 1.6),
    ("Traditional Festival Celebration", r"\b(?:parade|marching band|fire jugglers|festival stalls|procession|paper lanterns|festival street)\b", 1.7),
)
STORY_CUES = tuple((name,re.compile(pattern),weight) for name,pattern,weight in STORY_CUES)


def semantic_terms(rows,records):
    # Pool repeated views once per title. Use stems shared by inflected forms.
    counts = Counter()
    seen = set()
    for i in rows:
        title,gist,entity,rest,location,label,place = records[i]
        tag = (title,label,location)
        if tag in seen:
            continue
        seen.add(tag)
        for prefix,txt in (("t",title),("w",gist),("e",entity),("s",location)):
            words = WORD.findall(txt)
            counts.update({prefix+w[:5] for w in words if len(w)>=3})
            counts.update({prefix+a[:4]+"_"+b[:4] for a,b in zip(words,words[1:])})
        counts["label="+label] += 1
    return counts


def activity_profile(rows,gap,records):
    labels = Counter(records[i][5] for i in rows)
    intervals = gap[rows[1:]] if np.all(np.diff(rows)==1) else np.diff(np.cumsum(gap)[rows])
    intervals = intervals if len(intervals) else np.zeros(1)
    return np.array([np.log1p(len(rows)),np.log1p(intervals.sum()),
        *np.log1p(np.quantile(intervals,[.25,.50,.75,.90])),np.mean(intervals<10),
        *[np.sqrt(labels[tag]/len(rows)) for tag in PROFILE_LABELS]])

PROFILE_LABELS = "art wedding festival birthday graduation sports activity daily_life food portrait gathering scenery architecture performance document action vehicle".split()


def classify(scores,gap,noise,docs,records,model,names=None,semantic=None):
    prob = np.exp(scores-scores.max(axis=1,keepdims=True))
    prob /= prob.sum(axis=1,keepdims=True)
    places = np.array([r[-1] for r in records])
    place_changed = np.r_[True,places[1:]!=places[:-1]]
    same_venue = ~place_changed & (places!="")
    temporal_boundary = gap>np.where(same_venue,2700,1550)
    boundary = temporal_boundary | place_changed
    kind = np.full(len(gap),noise,dtype=int)
    ids = np.zeros(len(gap),dtype=int)
    now = gap.cumsum()
    story = 0
    last = None
    vocab,idf,W,bias = model
    def event_logits(rows):
        idx,x = pool_terms(docs,rows,vocab)
        x *= idf[idx]
        x /= max(1e-6,np.linalg.norm(x))
        score = bias + np.sum(x[:,None]*W[idx],axis=0)
        if semantic is not None:
            dictionary,scale,coef,profiles,profile_y = semantic
            terms = semantic_terms(rows,records)
            pairs = [(dictionary[t],n) for t,n in terms.items() if t in dictionary]
            if pairs:
                cols,counts = zip(*pairs)
                values = np.sqrt(counts)*scale[list(cols)]
                score += 3*(values@coef[list(cols)])/max(.0001,np.linalg.norm(values))
            profile=activity_profile(rows,gap,records)
            diff=profiles-profile
            diff[:,:7]*=np.array([1.8,.7,.10,.12,.20,.48,.8])
            dist=(diff*diff).sum(axis=1)
            evidence=np.empty(len(score))
            for c in range(len(score)):
                ds=dist[profile_y==c]
                count=min(4,len(ds))
                evidence[c]=np.partition(ds,count-1)[:count].mean() if count else 50.
            score-=1.5*np.clip(evidence-evidence.min(),0.,8.)
        return score

    signals = np.zeros_like(scores)
    if names is not None:
        labels = {name:i for i,name in enumerate(names)}
        for name, pattern, strength in STORY_CUES:
            if name in labels:
                signals[:,labels[name]] = [strength * bool(pattern.search(r[0]+" "+r[1])) for r in records]

    def cue_bonus(rows):
        return np.minimum(1.,4*signals[rows].astype(bool).mean(axis=0)) * signals[rows].max(axis=0)

    broad = np.zeros_like(scores)
    span_size = np.zeros(len(scores),dtype=int)
    for span in groups(temporal_boundary):
        broad[span] = event_logits(span) + cue_bonus(span)
        span_size[span] = len(span)
    segments = groups(boundary)
    recurrence = {}
    for rows in segments:
        place = places[rows[0]]
        if place and len(rows)>=5:
            recurrence.setdefault(place,[]).append((rows[0],event_logits(rows)))
    for rows in segments:
        local = event_logits(rows) + cue_bonus(rows)
        # Short stops on one outing inherit some context from the surrounding visit.
        weight = .78 if len(rows)<span_size[rows[0]] else 0.
        event_score = (1-weight)*local + weight*broad[rows[0]]
        event_score += .22*np.log(np.maximum(.001,prob[rows].mean(axis=0)))
        neighbors = [v for j,v in recurrence.get(places[rows[0]],[])
                     if abs(now[j]-now[rows[0]])>10800]
        if neighbors:
            event_score += .18*np.mean(neighbors,axis=0)
        category = event_score.argmax()
        if category==noise or (len(rows)<4 and prob[rows,noise].mean()>.23):
            continue
        relevant = rows[prob[rows,noise]<.72]
        if not len(relevant):
            continue
        first = relevant[0]
        same_place = last is not None and places[first]!="" and places[first]==places[last]
        limit = 2700 if same_place else 1800
        if last is None or kind[last]!=category or now[first]-now[last]>limit:
            story += 1
        ids[relevant] = story
        kind[relevant] = category
        last = relevant[-1]
    return kind,ids


def highlight_features(records,gap,ids,kind,docs,vocab):
    numeric,titles,labels = [],[],[]
    for title,gist,entity,rest,location,label,poi in records:
        base = VARIANT.sub("",title)
        titles.append(base)
        labels.append(label)
        numeric.append([len(title),len(gist),len(entity),len(rest),len(location),
                        title!=base,*[w in gist for w in QUALITY]])
    titles,labels = np.array(titles),np.array(labels)
    features = [np.array(numeric),np.column_stack((gap,np.r_[gap[1:],86400],kind))]
    # Bursts and adjacent shots of the same subject describe alternative views.
    id_change = np.r_[True,ids[1:]!=ids[:-1]]
    for cut in (np.r_[True,titles[1:]!=titles[:-1]],np.r_[True,labels[1:]!=labels[:-1]],gap>60):
        positions = np.empty((len(ids),5))
        for rows in groups(cut|(gap>60)|id_change):
            elapsed = np.cumsum(np.r_[0.,gap[rows[1:]]])
            positions[rows] = np.column_stack((np.full(len(rows),len(rows)),np.arange(len(rows)),
                np.arange(len(rows))[::-1],np.full(len(rows),elapsed[-1]),elapsed))
        features.append(positions)
    story = np.zeros((len(ids),8))
    for rows in pd.Series(ids).groupby(ids,sort=False).indices.values():
        counts,repeats = Counter(labels[rows]),Counter(titles[rows])
        story[rows] = np.column_stack((np.full(len(rows),len(rows)),np.arange(len(rows)),
            np.arange(len(rows))/max(1,len(rows)-1),[counts[s]/len(rows) for s in labels[rows]],
            [repeats[s] for s in titles[rows]],np.full(len(rows),len(repeats)),
            np.full(len(rows),len(counts)),np.full(len(rows),len(repeats)/len(rows))))
    features.append(story)
    words = np.zeros((len(ids),len(vocab)),dtype=np.uint8)
    for i,doc in enumerate(docs):
        words[i,[vocab[s] for s in doc if s in vocab]] = 1
    return np.column_stack([*features,words]).astype(np.float32)


def moments(gap,ids,records):
    labels = np.array([r[5] for r in records])
    return groups((gap>75)|np.r_[True,(labels[1:]!=labels[:-1])|(ids[1:]!=ids[:-1])])


def moment_features(X,bursts):
    # A burst can contain six near-duplicates. Estimate whether the subject
    # deserves a highlight separately from choosing its strongest frame.
    start = np.array([r[0] for r in bursts])
    peak = np.maximum.reduceat(X,start,axis=0)
    size = np.array([len(r) for r in bursts])
    means = np.add.reduceat(X[:,:55],start,axis=0)/size[:,None]
    return np.column_stack((peak,means,size))


def ranking_features(records, gap, ids, base, bursts):
    """Compare each shot with its alternatives and with the rest of its album."""
    titles = [VARIANT.sub("", row[0]) for row in records]
    tokens = [set(WORD.findall(row[1])) for row in records]
    measurements = np.asarray([
        [len(titles[i]), len(row[1]), len(row[2]), len(row[3]), len(tokens[i]),
         row[1].count(","), row[1].count("."), sum(w in row[1] for w in QUALITY)]
        for i,row in enumerate(records)
    ], dtype=np.float32)
    size = np.array([len(rows) for rows in bursts])
    starts = np.array([rows[0] for rows in bursts])
    relative = np.zeros((len(ids), 2 * measurements.shape[1] + 12), dtype=np.float32)
    dominant_style = [
        np.mean(gap < 10), np.mean((gap > 10) & (gap < 75)),
        np.mean((gap > 75) & (gap < 1500)), np.mean(size > 5),
        np.median(measurements[:,1]), np.mean(base[:,5]),
        np.mean([len(t.split()) for t in titles]),
    ]
    for rows in bursts:
        m = measurements[rows]
        unique_titles = Counter(titles[i] for i in rows)
        union = set().union(*(tokens[i] for i in rows))
        common = set.intersection(*(tokens[i] for i in rows))
        token_counts = Counter(word for i in rows for word in tokens[i])
        center = m.mean(axis=0)
        peak = m.max(axis=0)
        for rank, i in enumerate(rows):
            prior = tokens[i-1] if rank else set()
            following = tokens[i+1] if rank+1<len(rows) else set()
            overlap = lambda other: len(tokens[i]&other)/max(1,len(tokens[i]|other))
            relative[i] = [*(m[rank]-center),*(m[rank]-peak),
                unique_titles[titles[i]],len(unique_titles),overlap(prior),overlap(following),
                len(common),len(union),rank/max(1,len(rows)-1),len(rows)-rank-1,
                sum(token_counts[w] for w in tokens[i])/max(1,len(tokens[i])),
                gap[rows[0]],rank,np.log1p(gap[i])]
    extra = np.zeros((len(starts),6))
    for rows in pd.Series(starts).groupby(ids[starts],sort=False).indices.values():
        lengths = size[rows]
        extra[rows] = np.column_stack([
            lengths/lengths.mean(),lengths/lengths.max(),
            np.searchsorted(np.sort(lengths),lengths,side="right")/len(rows),
            np.arange(len(rows))/max(1,len(rows)-1),
            np.full(len(rows),len(rows)),np.full(len(rows),lengths.mean())])
    return np.column_stack((measurements,relative,np.repeat(extra,size,axis=0),
                            np.broadcast_to(dominant_style,(len(ids),len(dominant_style))),base)).astype(np.float32)


def subject_features(records,gap,ids):
    # Identify a scene from repeated subject descriptions, even when adjacent
    # frames have different labels or multiple scenes share the same label.
    n=len(ids)
    title=[set(WORD.findall(VARIANT.sub("",r[0]))) for r in records]
    entity=[set(WORD.findall(r[2])) for r in records]
    gist=[set(WORD.findall(r[1])) for r in records]
    def similarities(parts):
        out=np.zeros((n,4),dtype=np.float32)
        for i,a in enumerate(parts):
            for col,offset in enumerate((-2,-1,1,2)):
                j=i+offset
                if 0<=j<n and ids[j]==ids[i]:
                    b=parts[j]
                    out[i,col]=len(a&b)/max(1,len(a|b))
        return out
    t,e,g=map(similarities,(title,entity,gist))
    same=(t[:,1]>=.42)|((e[:,1]>.70)&(g[:,1]>.36))
    cut=(gap>900)|np.r_[True,ids[1:]!=ids[:-1]]|~same
    spans=groups(cut)
    blocks=np.empty((n,12))
    for rows in spans:
        first,last=rows[0],rows[-1]
        size=len(rows)
        elapsed=np.cumsum(np.r_[0.,gap[rows[1:]]])
        blocks[rows]=np.column_stack((np.full(size,size),np.arange(size),np.arange(size)[::-1],
            np.arange(size)/max(1,size-1),elapsed,np.full(size,elapsed[-1]),np.full(size,gap[first]),
            np.full(size,gap[last+1] if last+1<n else 86400),
            [len(gist[j]-gist[first]) for j in rows],[len(entity[j]-entity[first]) for j in rows],
            [len(gist[j]-gist[last]) for j in rows],[len(entity[j]-entity[last]) for j in rows]))
    return np.column_stack((t,e,g,blocks)).astype(np.float32),spans


def tree_scores(trees,X):
    logits = np.zeros(len(X))
    ix = np.arange(len(X))
    for feature,cut,left,right,value in zip(*trees):
        node = np.zeros(len(X),dtype=int)
        while True:
            col = feature[node]
            if np.all(col<0):
                break
            node = np.where(X[ix,np.maximum(col,0)]<=cut[node],left[node],right[node])
        logits += value[node]
    return logits


class _V3Pipeline:
    def __init__(self):
        spec = json.loads((DATA/"vocabulary.json").read_text(encoding="utf-8"))
        self.names = np.array(spec["classes"])
        with np.load(DATA/"subject.npz",allow_pickle=False) as aux:
            self.subject_forest = [aux[k] for k in ("features","cut","left","right","value")]
        with np.load(DATA/"semantic.npz",allow_pickle=False) as extra:
            self.semantic = ({word:i for i,word in enumerate(extra["terms"].tolist())},
                             extra["scale"],extra["coef"],extra["profiles"],extra["profile_y"])
        self.vocab,self.key_vocab = spec["story"],spec["key"]
        with np.load(DATA/"weights.npz",allow_pickle=False) as f:
            self.weights,self.bias = f["weights"],f["bias"]
            self.event_model = (self.vocab,f["idf"],f["event_weights"],f["event_bias"])
            self.forests = [[f[prefix+k] for k in ("features","cut","left","right","value")]
                            for prefix in ("","burst_","frame_","rank_")]

    def process_album(self,album:pd.DataFrame)->pd.DataFrame:
        out = album.copy()
        if not len(album):
            return out.assign(story_id="Noise",story_type="-",key_photo="-")
        order,gap,docs,records = extract(album)
        scores = np.broadcast_to(self.bias,(len(album),len(self.names))).copy()
        for i,doc in enumerate(docs):
            pairs = [(self.vocab[s],v) for s,v in doc.items() if s in self.vocab]
            if pairs:
                indices,weights = zip(*pairs)
                scores[i] += np.sum(self.weights[list(indices)]*np.asarray(weights)[:,None],axis=0)
        noise = int(np.flatnonzero(self.names=="-")[0])
        kind,ids = classify(scores,gap,noise,docs,records,self.event_model,self.names,self.semantic)
        X = highlight_features(records,gap,ids,kind,docs,self.key_vocab)
        bursts = moments(gap,ids,records)
        photo = tree_scores(self.forests[0],X)
        subject = tree_scores(self.forests[1],moment_features(X,bursts))
        frame = tree_scores(self.forests[2],X)
        ranking = tree_scores(self.forests[3],ranking_features(records,gap,ids,X,bursts))
        logits = photo.copy()
        for rows,score in zip(bursts,subject):
            # Conditional probabilities compete only with other views of this moment.
            relative = frame[rows]-np.max(frame[rows])
            relative -= np.log(np.exp(relative).sum())
            log_subject = -np.logaddexp(0.,-score)
            logits[rows] = .82*(-np.logaddexp(0.,-photo[rows]))+.18*(log_subject+relative)
            logits[rows] += 1.6 * ranking[rows]
            best = rows[np.argmax(logits[rows])]
            logits[rows] -= 2.5
            logits[best] += 2.5
        extra,spans = subject_features(records,gap,ids)
        enhanced = tree_scores(self.subject_forest,np.column_stack((extra,X)))
        logits += 1.5*enhanced
        for rows in spans:
            best=rows[np.argmax(logits[rows])]
            logits[rows]-=.9
            logits[best]+=.9
        self._state=(order,gap,docs,records,kind,ids,X,logits.copy())
        chosen = np.zeros(len(ids),dtype=bool)
        for k,rows in pd.Series(ids).groupby(ids,sort=False).indices.items():
            if k:
                count = max(1,round(len(rows)*.10))
                # Scale the selection to how clearly the best shots stand apart.
                values = logits[rows]
                lower,upper = values.min()-36.,values.max()+36.
                for _ in range(16):
                    midpoint = .5*(lower+upper)
                    likelihood = 1/(1+np.exp(np.clip((midpoint-values)/1.2,-50.,50.)))
                    if likelihood.sum()>count:
                        lower = midpoint
                    else:
                        upper = midpoint
                count = max(1,np.count_nonzero(likelihood>=.45))
                ranked = np.argsort(-values,kind="stable")
                chosen[rows[ranked[:count]]] = True
        inverse = np.argsort(order)
        out["story_id"] = np.array(["story_"+str(k) if k else "Noise" for k in ids])[inverse]
        out["story_type"] = self.names[kind[inverse]]
        out["key_photo"] = np.where(chosen[inverse],"Y","-")
        return out


"""Caption, composition, and within-subject comparison features; no target fields."""
import json,re
from collections import Counter
import numpy as np

NEW_TOKEN=re.compile(r'[^\W_]+')
NEW_PREFIX=re.compile(r'^(?:(?:another|second|third|closer|wider|tilted|blurred|cropped|side|vertical|horizontal|detail|wide|close|close-up|close up|different|slightly tilted|slightly blurred)(?: shot| view| angle)?(?: of |: ))+',re.I)
NEW_QUALITY_GROUPS=(
 'blur blurred blurry soft unfocused motion indistinct smudge',
 'tilted crooked diagonal slant skew',
 'crop cropped cut cutoff cutting edge partial half',
 'sharp clear crisp focused detail detailed readable',
 'wide wider whole full entire panoramic overview',
 'close closer zoom zoomed tight macro',
 'smile smiling smiles laugh laughing laughter cheerful happy',
 'group friends family crowd together people audience',
 'action jumping running dancing playing performing swimming',
 'face faces expression eyes looking gaze',
 'screen receipt document ticket menu poster sign notice',
 'reflection mirror selfie portrait',
 'foreground background behind front back frame corner',
 'empty deserted abandoned closed',
 'hands hand held holding phone camera finger',
 'sunset sunshine golden light lighting bright shadow dark',
)
NEW_QUALITY=[set(t.split()) for t in NEW_QUALITY_GROUPS]

def tokenize(t): return NEW_TOKEN.findall(str(t).lower())
def textdocs(records):
 out=[]
 for title,gist,entity,rest,scene,label,poi in records:
  d=Counter()
  for prefix,text in [('t',title),('g',gist),('e',entity),('r',rest),('s',scene)]:
   w=tokenize(text)
   d.update(prefix+':'+x for x in set(w))
   d.update(prefix+'2:'+a+' '+b for a,b in set(zip(w,w[1:])))
   if prefix=='t': d['first:'+(' '.join(w[:2]))]+=1
  d['label:'+label]+=1
  out.append(d)
 return out

def features(album,order,gap,records,ids,kind,vocab,old_numeric=None):
 n=len(records);docs=textdocs(records)
 lexical=np.zeros((n,len(vocab)),np.float32)
 for i,d in enumerate(docs):
  for t,v in d.items():
   if t in vocab:lexical[i,vocab[t]]=v
 titles=[NEW_PREFIX.sub('',r[0]) for r in records]
 tt=[set(tokenize(t)) for t in titles]
 gt=[set(tokenize(r[1])) for r in records]
 et=[set(tokenize(r[2])) for r in records]
 attrs=[]
 for raw in album.iloc[order].Caption:
  try:c=json.loads(raw)
  except (ValueError,TypeError):c={}
  if not isinstance(c,dict):c={}
  main=c.get('<MAIN_ENTITY>',{});attr=Counter();types=Counter();details=[]
  for k,v in main.items() if isinstance(main,dict) else []:
   types[re.sub(r'\d','',k).lower()]+=1
   if isinstance(v,dict):
    attr.update(v.keys());details.extend(str(x) for key,x in v.items() if key in ('detail','action','facial_expression'))
  attrs.append([sum(types.values()),*[(types[k]) for k in ('<human>','<people>','<animal>','<goods>','<document>','<food>','<appliance>')],
                *[attr[k] for k in ('detail','action','facial_expression','name','category','top','hair','age')],
                len(' '.join(details)),sum(len(v) for v in details)])
 measurements=[]
 for i,r in enumerate(records):
  title,gist,entity,rest,scene,label,poi=r
  tw=tokenize(title);gw=tokenize(gist); ew=tokenize(entity)
  measurements.append([len(title),len(gist),len(entity),len(rest),len(tw),len(gw),len(ew),len(gt[i]),len(et[i]),
    title!=titles[i],gist.count(','),gist.count('.'),gist.count(';'),
    *[sum(w in q for w in tw) for q in NEW_QUALITY],*[sum(w in q for w in gw) for q in NEW_QUALITY],
    len(tt[i]&gt[i])/max(1,len(tt[i])),len(tt[i]&et[i])/max(1,len(tt[i])),
    *attrs[i]])
 m=np.asarray(measurements,np.float32)
 def sim(a,b):return len(a&b)/max(1,len(a|b))
 neighbor=np.zeros((n,25),np.float32)
 for i in range(n):
  vals=[]
  for off in (-3,-2,-1,1,2,3):
   j=i+off
   vals.extend([sim(tt[i],tt[j]),sim(gt[i],gt[j]),sim(et[i],et[j]),float(records[i][5]==records[j][5])] if 0<=j<n and ids[i]==ids[j] else [0]*4)
  neighbor[i]=[*vals,np.log1p(max(0,gap[i]))]
 # Subject runs use semantic similarity and the event identity, without a 60-second cut.
 cut=np.ones(n,bool)
 for i in range(1,n):
  same=sim(tt[i],tt[i-1])>=.40 or (sim(et[i],et[i-1])>=.65 and sim(gt[i],gt[i-1])>=.30)
  cut[i]=ids[i]!=ids[i-1] or gap[i]>900 or not same
 spans=np.split(np.arange(n),np.flatnonzero(cut[1:])+1)
 context=np.zeros((n,2*m.shape[1]+13),np.float32)
 clock=np.cumsum(gap)
 for rows in spans:
  vals=m[rows]; center=vals.mean(0);peak=vals.max(0);unique_titles=len(set(titles[j] for j in rows))
  for rank,i in enumerate(rows):
   context[i]=[*list(vals[rank]-center),*list(vals[rank]-peak),len(rows),rank,len(rows)-1-rank,
      rank/max(1,len(rows)-1),clock[i]-clock[rows[0]],clock[rows[-1]]-clock[i],
      clock[rows[-1]]-clock[rows[0]],gap[rows[0]],gap[rows[-1]+1] if rows[-1]+1<n else 86400,
      unique_titles,sim(gt[i],gt[rows[0]]),sim(gt[i],gt[rows[-1]]),int(i==rows[0])]
 span_sizes={}
 for span in spans:span_sizes.setdefault(int(ids[span[0]]),[]).append(len(span))
 story=np.zeros((n,16),np.float32)
 for sid in np.unique(ids):
  rows=np.flatnonzero(ids==sid);tc=Counter(titles[i] for i in rows);lc=Counter(records[i][5] for i in rows)
  freq=np.array([tc[titles[i]] for i in rows]); sizes=np.array(span_sizes[int(sid)])
  story[rows]=np.column_stack([np.full(len(rows),len(rows)),np.arange(len(rows))/max(1,len(rows)-1),
   freq,freq/len(rows),[lc[records[i][5]]/len(rows) for i in rows],
   np.full(len(rows),len(tc)),np.full(len(rows),len(lc)),np.full(len(rows),len(sizes)),
   np.full(len(rows),sizes.mean()),np.full(len(rows),sizes.max()),
   np.full(len(rows),np.mean(sizes==1)),np.full(len(rows),np.mean(sizes>5)),
   np.full(len(rows),clock[rows[-1]]-clock[rows[0]]),np.full(len(rows),np.mean(gap[rows]<10)),
   np.full(len(rows),m[rows,1].mean()),np.full(len(rows),m[rows,9].mean())])
 return np.column_stack((m,neighbor,context,story,kind,old_numeric if old_numeric is not None else np.zeros((n,0)),lexical)).astype(np.float32),spans


def _pooled_story(self,rows,gap,docs,records):
    vocab,idf,W,bias=self.event_model
    idx,x=pool_terms(docs,rows,vocab);x*=idf[idx];x/=max(1e-6,np.linalg.norm(x))
    scores=bias+(x[:,None]*W[idx]).sum(axis=0)
    dictionary,scale,coef,profiles,profile_y=self.semantic
    terms=semantic_terms(rows,records)
    pairs=[(dictionary[t],n) for t,n in terms.items() if t in dictionary]
    if pairs:
        cols,counts=zip(*pairs);values=np.sqrt(counts)*scale[list(cols)]
        scores+=3*(values@coef[list(cols)])/max(1e-6,np.linalg.norm(values))
    profile=activity_profile(rows,gap,records);diff=profiles-profile
    diff[:,:7]*=np.array([1.8,.7,.1,.12,.20,.48,.8]);dist=(diff*diff).sum(axis=1)
    evidence=[]
    for c in range(len(scores)):
        ds=dist[profile_y==c];count=min(4,len(ds))
        evidence.append(np.partition(ds,count-1)[:count].mean() if count else 50.)
    evidence=np.array(evidence);scores-=.3*np.clip(evidence-evidence.min(),0,8.)
    text=' '.join(records[i][0]+' '+records[i][1] for i in rows)
    for name,pattern,strength in STORY_CUES:
        if pattern.search(text):scores[list(self.names).index(name)]+=strength
    return int(np.argmax(scores))


class _V4Pipeline(_V3Pipeline):
    """Caption rank ensemble with event-first classification. Offline NumPy/pandas."""
    def __init__(self):
        super().__init__()
        self.new_vocab=json.loads((DATA/'highlight_vocabulary.json').read_text('utf-8'))
        self.new_forests=[]
        for name in ('binary','rank'):
            with np.load(DATA/('highlight_'+name+'.npz'),allow_pickle=False) as f:
                self.new_forests.append([f[k] for k in ('features','cut','left','right','value')])

    def process_album(self,album:pd.DataFrame)->pd.DataFrame:
        if not len(album):return album.copy().assign(story_id='Noise',story_type='-',key_photo='-')
        super().process_album(album)
        order,gap,docs,records,old_kind,old_ids,old_X,old_score=self._state
        X,spans=features(album,order,gap,records,old_ids,old_kind,self.new_vocab,
                         old_X[:,:old_X.shape[1]-len(self.key_vocab)])
        values=np.column_stack((old_score,*[tree_scores(f,X) for f in self.new_forests]))
        # A category decision must not introduce a boundary inside a continuous event.
        ids=np.zeros(len(album),int);last=None;story=0;clock=np.cumsum(gap)
        for i in np.flatnonzero(old_kind):
            if last is None or clock[i]-clock[last]>1550:story+=1
            ids[i]=story;last=i
        kind=np.zeros(len(album),int)
        for sid in np.unique(ids):
            if sid:
                rows=np.flatnonzero(ids==sid);kind[rows]=_pooled_story(self,rows,gap,docs,records)
        ids[kind==0]=0
        span_id=np.repeat(np.arange(len(spans)),[len(rows) for rows in spans])
        chosen=np.zeros(len(album),bool)
        for sid in np.unique(ids):
            if not sid:continue
            rows=np.flatnonzero(ids==sid);v=values[rows]
            v=(v-v.mean(axis=0))/np.maximum(.5,v.std(axis=0))
            ranking=.75*v[:,0]+.25*(.4*v[:,1]+.6*v[:,2])
            for subject in np.unique(span_id[rows]):
                rr=np.flatnonzero(span_id[rows]==subject);best=rr[np.argmax(ranking[rr])]
                ranking[rr]-=.5;ranking[best]+=.5
            count=min(len(rows),max(1,round(.1*len(rows))))
            chosen[rows[np.argsort(-ranking,kind='stable')[:count]]]=True
        inv=np.argsort(order);out=album.copy()
        out['story_id']=np.where(ids,'story_'+ids.astype(str),'Noise')[inv]
        out['story_type']=self.names[kind[inv]]
        out['key_photo']=np.where(chosen[inv],'Y','-')
        self._v5_state=(order,gap,docs,records,old_kind,old_ids,old_X,old_score,X,spans,values,ids,kind)
        del self._state
        return out


"""Visible caption style and composition features shared by every album."""
import json,re
import numpy as np
PHRASES=('a close view of','the camera looks down','fills the frame','the light is brighter','the camera is','the subject ',
 'out of focus','slightly blurred','background blurred','blurred background','eyes closed','eyes half closed','half turned',
 'thumb covering','hand covering','cut off','cropped','tilted','wide view','wider view','close view','close-up',
 'centre of the frame','center of the frame','sharp','smiling','laughing','toast','selfie','group','pose','blur','foreground','background')
def caption_style_features(album,order,gap,records):
 rows=[]
 for j,r in enumerate(records):
  try:raw=json.loads(album.Caption.iloc[order[j]])
  except (ValueError,TypeError):raw={}
  if not isinstance(raw,dict):raw={}
  gist=str(raw.get('<GIST>',''));clean=re.sub('<[^>]*>','',gist).strip();title=r[0];g=r[1]
  phrases=[g.count(p) for p in PHRASES]
  # Describe negative camera cues separately from a deliberately blurred background.
  blur_bad=bool(re.search(r'(?:subject|face|person|people|human|runner|hand|camera).{0,30}blur|blur.{0,30}(?:subject|face|person|people|runner)',g))
  blur_bg=bool(re.search(r'(?:background|behind).{0,20}(?:blur|focus)|(?:blur|focus).{0,20}(?:background|behind)',g))
  main=raw.get('<MAIN_ENTITY>',{});attr=[];values=[]
  if not isinstance(main,dict):main={}
  for v in main.values() if isinstance(main,dict) else []:
   if isinstance(v,dict):attr.extend(v.keys());values.extend(str(x) for x in v.values())
  rows.append([*phrases,int(clean[:1].islower()),len(clean.split()),len(title.split()),
    len(main),len(attr),len(set(attr)),sum(len(v.split()) for v in values),
    attr.count('gender'),attr.count('age'),attr.count('hair'),attr.count('facial_expression'),
    int(blur_bad),int(blur_bg),g.rfind(',')/max(1,len(g)),len(g.split(',')),
    np.log1p(max(0,gap[j])),np.log1p(max(0,gap[j+1] if j+1<len(gap) else 86400))])
 X=np.asarray(rows,np.float32)
 # These descriptors let the same quality evidence adapt to album writing style.
 idx=[0,1,2,3,5,6,9,10,14,18,19,20,21,34,35,36,37,38,39,40,41,42,43,44,45]
 idx=[i for i in idx if i<X.shape[1]]
 context=np.r_[X[:,idx].mean(0),X[:,idx].std(0),np.mean(gap<10),np.mean(gap<75)]
 return np.column_stack((X,np.broadcast_to(context,(len(X),len(context))))).astype(np.float32)


def highlight_text_docs(album,order,gap,records,ids,kind):
 docs=[]
 for i,(title,gist,entity,rest,scene,label,poi) in enumerate(records):
  try:cap=json.loads(album.Caption.iloc[order[i]])
  except (ValueError,TypeError):cap={}
  if not isinstance(cap,dict):cap={}
  d=Counter()
  for prefix,text,weight in [('t',title,1.3),('g',gist,1.),('e',entity,.5),('r',rest,.35),('s',scene,.35)]:
   words=re.findall(r'[^\W_]+',str(text).lower())
   for n in (1,2,3):
    if prefix not in ('t','g') and n>1:continue
    for j in range(len(words)-n+1):
     phrase=' '.join(words[j:j+n]);d[prefix+':'+phrase]+=weight/np.sqrt(n)
     if n==1 and prefix in ('t','g'):d['k'+str(kind[i])+':'+phrase]+=.35
  main=cap.get('<MAIN_ENTITY>',{})
  for key,val in main.items() if isinstance(main,dict) else []:
   if isinstance(val,dict):
    for attr in ('action','detail','facial_expression','category'):
     for word in re.findall(r'[^\W_]+',str(val.get(attr,'')).lower()):d[attr+':'+word]+=1.
  d['label:'+label]=1.;d['kind:'+str(kind[i])]=1.
  docs.append(d)
 # Text shared by alternative shots should cancel in the conditional model.
 return docs


"""Compact linear/categorical-tree ensemble and expected-F1 decoder."""
def _v5_linear_scores(self,album,order,gap,records,ids,kind):
    docs=highlight_text_docs(album,order,gap,records,ids,kind)
    out=np.full(len(records),self.linear_coef[-1])
    for i,doc in enumerate(docs):
        pairs=[(self.linear_vocab[t],v) for t,v in doc.items() if t in self.linear_vocab]
        if pairs:
            ix,weights=zip(*pairs);ix=np.asarray(ix);x=np.sqrt(weights)*self.linear_idf[ix]
            out[i]+=float(x@self.linear_coef[ix])/max(1e-8,np.linalg.norm(x))
    return out

def _v5_cat_scores(model,X):
    features,thresholds,depths,leaves,scale,bias=model
    score=np.zeros(len(X))
    for tree in range(len(depths)):
        index=np.zeros(len(X),dtype=np.int32)
        for depth in range(int(depths[tree])):
            index|=(X[:,features[tree,depth]]>thresholds[tree,depth]).astype(np.int32)<<depth
        score+=leaves[tree,index]
    return scale*score+bias

def _v5_normalize(values,ids):
    out=values.copy()
    if out.ndim==1:out=out[:,None]
    for sid in np.unique(ids):
        if sid:
            rr=np.flatnonzero(ids==sid);out[rr]=(out[rr]-out[rr].mean(axis=0))/np.maximum(.5,out[rr].std(axis=0))
    return out

def _v5_probabilities(value,ids,span_ids):
    out=np.zeros(len(value));temperature=.15
    for sid in np.unique(ids):
        if not sid:continue
        rr=np.flatnonzero(ids==sid);v=value[rr].copy()
        for span in np.unique(span_ids[rr]):
            q=np.flatnonzero(span_ids[rr]==span);best=q[np.argmax(v[q])];v[q]-=.5;v[best]+=.5
        expected=max(1,round(.1*len(rr)));lo=v.min()-40*temperature;hi=v.max()+40*temperature
        for _ in range(30):
            cut=.5*(lo+hi);p=1/(1+np.exp(np.clip((cut-v)/temperature,-60,60)))
            if p.sum()>expected:lo=cut
            else:hi=cut
        out[rr]=1/(1+np.exp(np.clip((.5*(lo+hi)-v)/temperature,-60,60)))
    return out

class SolutionPipeline(_V4Pipeline):
    def __init__(self):
        super().__init__()
        self.linear_vocab=json.loads((DATA/'linear_vocabulary.json').read_text('utf8'))
        with np.load(DATA/'linear_highlights.npz',allow_pickle=False) as z:
            self.linear_coef=z['coef'];self.linear_idf=z['idf']
        with np.load(DATA/'caption_trees.npz',allow_pickle=False) as z:
            self.caption_trees=[z[k] for k in ('features','thresholds','depths','leaves','scale','bias')]

    def process_album(self,album:pd.DataFrame)->pd.DataFrame:
        if not len(album):return album.copy().assign(story_id='Noise',story_type='-',key_photo='-')
        out=super().process_album(album)
        order,gap,docs,records,old_kind,old_ids,old_X,old_score,X,spans,values,ids,kind=self._v5_state
        linear_raw=_v5_linear_scores(self,album,order,gap,records,ids,kind)
        linear=_v5_normalize(linear_raw,ids)[:,0]
        style=caption_style_features(album,order,gap,records)
        caption_raw=_v5_cat_scores(self.caption_trees,np.column_stack((X,style)))
        caption=_v5_normalize(caption_raw,ids)[:,0]
        v=_v5_normalize(values,ids);base=.75*v[:,0]+.25*(.4*v[:,1]+.6*v[:,2])
        ranking=.75*(.7*base+.3*linear)+.25*caption
        span_ids=np.repeat(np.arange(len(spans)),[len(rr) for rr in spans])
        p=_v5_probabilities(ranking,ids,span_ids);selected=np.zeros(len(album),bool)
        if p.sum()>1e-12:
            sorted_rows=np.argsort(-p,kind='stable');cumulative=np.cumsum(p[sorted_rows])
            expected_f1=2*cumulative/(np.arange(len(p))+1+p.sum());count=int(np.argmax(expected_f1))+1
            selected[sorted_rows[:count]]=True
        out['key_photo']=np.where(selected[np.argsort(order)],'Y','-')
        self._metadata_state=(X[:,:X.shape[1]-len(self.new_vocab)],style)
        self._calibration_state=(np.column_stack((values,linear_raw,caption_raw)),ids,span_ids,kind,order)
        self._v9_titles=[r[0] for r in records]
        self._fragment_seed=(old_kind.copy(),old_ids.copy())
        del self._v5_state
        return out


def stack_features(raw,ids,spans,kind):
 standardized=_v5_normalize(raw,ids);n=len(ids);context=np.zeros((n,19),np.float32)
 ensemble=.75*(.7*(.75*standardized[:,0]+.25*(.4*standardized[:,1]+.6*standardized[:,2]))+.3*standardized[:,3])+.25*standardized[:,4]
 relative=np.zeros((n,10),np.float32)
 for sid in np.unique(ids):
  if not sid:continue
  rr=np.flatnonzero(ids==sid);v=ensemble[rr];rank=np.empty(len(rr),int);rank[np.argsort(-v,kind='stable')]=np.arange(len(rr));pcts=rank/max(1,len(rr)-1)
  sizes=np.array([np.sum(spans[rr]==p) for p in np.unique(spans[rr])]);top=np.sort(v)[::-1]
  context[rr,:9]=np.column_stack((np.full(len(rr),np.log1p(len(rr))),rank,pcts,top[0]-v,v-v.mean(),np.full(len(rr),v.std()),np.full(len(rr),top[0]-top[min(1,len(top)-1)]),np.full(len(rr),np.log1p(len(sizes))),np.full(len(rr),sizes.mean())))
  relative[rr,:5]=raw[rr]-raw[rr].mean(0)
 for span in np.unique(spans):
  rr=np.flatnonzero(spans==span);v=ensemble[rr];rank=np.empty(len(rr),int);rank[np.argsort(-v,kind='stable')]=np.arange(len(rr));relative[rr,5:]=raw[rr]-raw[rr].max(0)
  context[rr,9:]=np.column_stack((np.full(len(rr),np.log1p(len(rr))),np.arange(len(rr)),np.arange(len(rr))[::-1],rank,rank/max(1,len(rr)-1),v.max()-v,v-v.mean(),np.full(len(rr),v.std()),np.full(len(rr),v.max()),np.full(len(rr),v.mean())))
 onehot=np.eye(20,dtype=np.float32)[kind]
 return np.column_stack((raw,standardized,relative,context,onehot,ensemble)).astype(np.float32)


_UncalibratedPipeline=SolutionPipeline
class SolutionPipeline(_UncalibratedPipeline):
    def __init__(self):
        super().__init__()
        with np.load(DATA/'score_calibration.npz',allow_pickle=False) as z:
            self.calibration_forest=[z[k] for k in ('features','cut','left','right','value')]
        with np.load(DATA/'metadata_calibration.npz',allow_pickle=False) as z:
            self.metadata_forest=[z[k] for k in ('features','cut','left','right','value')]
        with np.load(DATA/'scene_inclusion.npz',allow_pickle=False) as z:
            self.scene_forest=[z[k] for k in ('features','cut','left','right','value')]
        with np.load(DATA/'frame_choice.npz',allow_pickle=False) as z:
            self.frame_forest=[z[k] for k in ('features','cut','left','right','value')]
    def process_album(self,album:pd.DataFrame)->pd.DataFrame:
        if not len(album):return album.copy().assign(story_id='Noise',story_type='-',key_photo='-')
        out=super().process_album(album)
        raw,ids,spans,kind,order=self._calibration_state
        X=stack_features(raw,ids,spans,kind);logit=tree_scores(self.calibration_forest,X)
        numeric,style=self._metadata_state
        extended=np.column_stack((X,numeric,style))
        metadata_logit=tree_scores(self.metadata_forest,extended)
        logit=0.5*logit+0.5*metadata_logit
        del self._metadata_state
        groups=_v9_title_groups(self._v9_titles,ids)
        group_X,frame_X=_v9_group_features(extended,groups)
        group_probability=1/(1+np.exp(np.clip(-tree_scores(self.scene_forest,group_X),-60,60))) if len(groups) else np.empty(0)
        frame_score=tree_scores(self.frame_forest,frame_X)
        selected=_v9_decode(logit,ids,groups,group_probability,frame_score,.25,.5,.7)
        del self._v9_titles
        out['key_photo']=np.where(selected[np.argsort(order)],'Y','-')
        del self._calibration_state
        return out

import unicodedata
from collections import defaultdict

def _v9_title_groups(titles,ids,mode='raw'):
 groups=defaultdict(list)
 for i,(title,sid) in enumerate(zip(titles,ids)):
  title=str(title).lower()
  title=' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',title)))
  groups[(int(sid),title if title else '#'+str(i))].append(i)
 return [np.asarray(rr,dtype=int) for (sid,title),rr in groups.items() if sid]

def _v9_group_features(X,groups):
 out=[];frame=np.zeros((len(X),X.shape[1]+48),np.float32)
 for rr in groups:
  v=X[rr];mean=v.mean(0);peak=v.max(0);glen=len(rr);raw=v[:,:20];rel=np.column_stack((raw-raw.mean(0),raw-raw.max(0),np.full(glen,np.log1p(glen)),np.arange(glen),np.arange(glen)[::-1],np.arange(glen)/max(1,glen-1),np.full(glen,rr[-1]-rr[0]+1),rr-rr[0],rr[-1]-rr,np.full(glen,glen/max(1,rr[-1]-rr[0]+1))))
  frame[rr]=np.column_stack((v,rel));out.append(np.r_[mean,peak,v[:,:10].min(0),np.log1p(glen),glen,max(1,rr[-1]-rr[0]+1),glen/max(1,rr[-1]-rr[0]+1)])
 return np.asarray(out,np.float32),frame

def _v9_decode(logit,ids,groups,pg,rf,scene_weight,frame_weight,temperature=1.,linear_score=None,linear_weight=0.):
 p=1/(1+np.exp(np.clip(-logit,-60,60)));p[ids==0]=0;marginal=np.zeros(len(p));eligible=np.zeros(len(p),bool)
 for gi,rr in enumerate(groups):
  old=np.clip(p[rr].sum(),1e-6,1-1e-6);new=np.clip(pg[gi],1e-6,1-1e-6);group_logit=(1-scene_weight)*np.log(old/(1-old))+scene_weight*np.log(new/(1-new));group_p=1/(1+np.exp(-group_logit));r=rf[rr];v=logit[rr]+frame_weight*(r-r.mean())/max(.5,r.std())
  if linear_score is not None:
   lin=linear_score[rr];v+=linear_weight*(lin-lin.mean())/max(.5,lin.std())
  v=v/temperature;v=np.exp(v-v.max());marginal[rr]=group_p*v/v.sum();eligible[rr[np.argmax(v)]]=True
 rr=np.flatnonzero(eligible);rr=rr[np.argsort(-marginal[rr],kind='stable')];selected=np.zeros(len(p),bool)
 if len(rr) and marginal.sum()>0:
  f1=2*np.cumsum(marginal[rr])/(np.arange(len(rr))+1+marginal.sum());selected[rr[:int(np.argmax(f1))+1]]=True
 return selected


class _EventTokenizer:
 def __init__(self,path):
  self.vocab={w:i for i,w in enumerate(path.read_text('utf8').splitlines())};self.word_cache={}
 def token_ids(self,text,max_length=128):
  text=''.join(c for c in unicodedata.normalize('NFD',text.lower()) if unicodedata.category(c)!='Mn')
  pieces=[]
  for word in re.findall(r'[^\W_]+|[^\w\s]|_',text):
   if word in self.word_cache:encoded=self.word_cache[word]
   elif word in self.vocab:encoded=[self.vocab[word]];self.word_cache[word]=encoded
   else:
    encoded=[];start=0
    while start<len(word) and len(word)<=100:
     end=len(word);found=None
     while start<end:
      part=word[start:end] if not start else '##'+word[start:end]
      if part in self.vocab:found=self.vocab[part];break
      end-=1
     if found is None:encoded=[self.vocab['[UNK]']];break
     encoded.append(found);start=end
    if not encoded:encoded=[self.vocab['[UNK]']]
    self.word_cache[word]=encoded
   pieces.extend(encoded)
   if len(pieces)>=max_length-2:break
  return [self.vocab['[CLS]'],*pieces[:max_length-2],self.vocab['[SEP]']]

def _event_summaries(album,order,records,rows):
 from collections import Counter
 unique=[];seen=set()
 for i in rows:
  title=records[i][0]
  if title not in seen:seen.add(title);unique.append(i)
 selected=[unique[j] for j in np.linspace(0,len(unique)-1,min(16,len(unique))).astype(int)]
 place=album.iloc[order[rows]][['POI_cat','AOI_cat']].fillna('').astype(str)
 category=Counter(place.POI_cat).most_common(1)[0][0]
 prefix='Photos of an event at '+category+'. '
 titles=prefix+'. '.join(records[i][0] for i in selected)
 gists=prefix+'. '.join(' '.join(records[i][1].split()[:20]) for i in selected[::2])
 return titles,gists

def _event_tokens(t,texts,length=192):
 out=np.zeros((len(texts),length),np.int64)
 for i,text in enumerate(texts):
  ids=t.token_ids(text,max_length=512)
  if len(ids)>length:ids=ids[:143]+[t.vocab['[SEP]']]+ids[-48:]
  out[i,:len(ids)]=ids
 return out

def _event_scores(self,rows,gap,docs,records):
    vocab,idf,W,bias=self.event_model
    idx,x=pool_terms(docs,rows,vocab);x*=idf[idx];x/=max(1e-6,np.linalg.norm(x))
    scores=bias+(x[:,None]*W[idx]).sum(axis=0)
    dictionary,scale,coef,profiles,profile_y=self.semantic
    terms=semantic_terms(rows,records)
    pairs=[(dictionary[t],n) for t,n in terms.items() if t in dictionary]
    if pairs:
        cols,counts=zip(*pairs);values=np.sqrt(counts)*scale[list(cols)]
        scores+=3*(values@coef[list(cols)])/max(1e-6,np.linalg.norm(values))
    profile=activity_profile(rows,gap,records);diff=profiles-profile
    diff[:,:7]*=np.array([1.8,.7,.1,.12,.20,.48,.8]);dist=(diff*diff).sum(axis=1)
    evidence=[]
    for c in range(len(scores)):
        ds=dist[profile_y==c];count=min(4,len(ds))
        evidence.append(np.partition(ds,count-1)[:count].mean() if count else 50.)
    evidence=np.array(evidence);scores-=.3*np.clip(evidence-evidence.min(),0,8.)
    text=' '.join(records[i][0]+' '+records[i][1] for i in rows)
    for name,pattern,strength in STORY_CUES:
        if pattern.search(text):scores[list(self.names).index(name)]+=strength
    return scores


import io
import lzma


class Asset(io.BytesIO):
    def read_text(self, encoding="utf-8"):
        return self.getvalue().decode(encoding)


class LegacyAssets:
    def __init__(self, path):
        self.files = {}
        raw = lzma.decompress(path.read_bytes(), memlimit=96 * 1024 ** 2)
        with np.load(io.BytesIO(raw), allow_pickle=False) as package:
            metadata = json.loads(package["metadata"].tobytes())
            for name, fields in metadata.items():
                if name.endswith(".json"):
                    self.files[name] = package[fields["text"]["path"]].tobytes()
                    continue
                arrays = {}
                for key, entry in fields.items():
                    value = package[entry["path"]]
                    dtype = np.dtype(entry["dtype"])
                    if "scale" in entry:
                        value = value.astype(dtype) * package[entry["scale"]].astype(dtype)
                    arrays[key] = value.astype(dtype, copy=False)
                buffer = io.BytesIO()
                np.savez(buffer, **arrays)
                self.files[name] = buffer.getvalue()

    def __truediv__(self, filename):
        return Asset(self.files[filename])


def load_legacy_highlights(model_path):
    global DATA
    DATA = LegacyAssets(model_path)
    return SolutionPipeline()
