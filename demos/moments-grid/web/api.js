import { pack } from './export.js'

const MODE = new URLSearchParams(location.search).get('mode') === 'mock' ? 'mock' : 'auto'
let mock = MODE === 'mock'
const albums = new Map()
const sessions = new Map()
export const labels = {portrait:'人像', landscape:'风景', street:'街景', food:'美食', other:'其他'}
export const styles = {casual:'松弛日常', minimal:'极简金句', travel:'旅行记录', witty:'幽默俏皮'}
export const sizes = [9,6,4,3,1]
const categories = 'lplpsflslfpslfos'
const types = {l:'landscape',p:'portrait',s:'street',f:'food',o:'other'}
const pad = n => String(n).padStart(2,'0')

async function request(path, body, fallback, signal) {
  if (mock) return fallback()
  const form = body instanceof FormData
  const res = await fetch('/api/'+path, {
    method: body ? 'POST' : 'GET', signal,
    headers: body && !form ? {'Content-Type':'application/json'} : {},
    body: body ? (form ? body : JSON.stringify(body)) : undefined
  })
  if (!res.ok) {
    let detail = ''
    try { detail = (await res.json())?.error?.message || '' } catch {}
    throw Error(detail || ('接口请求失败 '+res.status))
  }
  if (path === 'export') return {zip:await res.blob(), referenceUrl:res.headers.get('X-Reference-Url')}
  return res.json()
}

function photo(index, group, url, width, height, variant=0) {
  const category = types[categories[group%16]]
  const bad = group === 14
  const high = .68 - variant*.11 - (group%5)*.04
  const scoreProbs = bad ? [.8,.15,.05,0,0] : [.01,.02,.08,.89-high,high]
  const id = 'p_'+pad(index+1)
  return {
    id,filename:id+'.jpg',thumbUrl:url,fullUrl:url,width,height,
    takenAt:'2026-10-03T'+pad(8+group%12)+':20:0'+variant,
    burstGroupId:'g_'+pad(group+1),burstSize:1,sharpness:bad?.08:.95-variant*.1,
    category,categorySource:group%3?'embedding':'decision_choice',
    themeScore:0,excludePenalty:0,scoreProbs,
    qualityScore:scoreProbs.reduce((sum,p,i)=>sum+p*i/4,0)
  }
}

async function sample() {
  const atlas = new Image()
  atlas.src = './travel.jpg'
  await atlas.decode()
  const canvas = document.createElement('canvas')
  const photos = []
  for (const g of [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,0,0,3,3,3,4,4]) {
    const v = photos.filter(p=>p.burstGroupId==='g_'+pad(g+1)).length
    canvas.width = 378-v*28
    canvas.height = 250-v*12
    canvas.getContext('2d').drawImage(atlas,-384*(g%4)-3-v*10,-256*Math.floor(g/4)-3-v*6)
    photos.push(photo(photos.length,g,canvas.toDataURL('image/jpeg',.91),canvas.width,canvas.height,v))
  }
  const life = new Image()
  life.src = './life.jpg'
  await life.decode()
  const subjects = 'oopplollopff'
  canvas.width = Math.floor(life.width/4)-8
  canvas.height = Math.floor(life.height/3)-8
  for (let i=0; i<subjects.length; i++) {
    const x = Math.floor(i%4*life.width/4)+4
    const y = Math.floor(Math.floor(i/4)*life.height/3)+4
    canvas.getContext('2d').drawImage(life,-x,-y)
    const item = photo(photos.length,16+i,canvas.toDataURL('image/jpeg',.91),canvas.width,canvas.height)
    item.category = types[subjects[i]]
    item.takenAt = '2026-10-04T'+pad(9+i)+':00:00'
    photos.push(item)
  }
  const commons = await (await fetch('./commons/photos.json')).json()
  for (const entry of commons) {
    const {filename,width,height,category,id} = entry
    const item = photo(photos.length,photos.length,'./commons/'+filename,width,height)
    photos.push({...item,id,filename,category,takenAt:undefined})
  }
  for (const p of photos) p.burstSize = photos.filter(x=>x.burstGroupId===p.burstGroupId).length
  albums.set('sample',photos)
  return {albumName:'旅行与生活样例',photos}
}

async function upload(files) {
  const photos = []
  for (const file of files) {
    const img = new Image()
    img.src = URL.createObjectURL(file)
    try { await img.decode() } catch { URL.revokeObjectURL(img.src); continue }
    const p = photo(photos.length,photos.length,img.src,img.width,img.height)
    photos.push({...p,filename:file.name,takenAt:undefined,sharpness:.9})
  }
  if (!photos.length) throw Error('请选择浏览器可预览的照片')
  const sessionId = 'local_'+Date.now()
  albums.set(sessionId,photos)
  return {sessionId,photos}
}

export async function sheet(photos, numbered=false) {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 720
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = '#fff'
  ctx.fillRect(0,0,720,720)
  const side = 720/(photos.length===1?1:photos.length===4?2:3)
  for (const [i,p] of photos.entries()) {
    const img = new Image()
    img.src = p.thumbUrl
    await img.decode()
    const edge = Math.min(img.width,img.height)
    const x = i*side%720, y = Math.floor(i*side/720)*side
    ctx.drawImage(img,(img.width-edge)/2,(img.height-edge)/2,edge,edge,x,y,side-3,side-3)
    if (numbered) {
      ctx.fillStyle = '#000a'
      ctx.fillRect(x,y,52,42)
      ctx.fillStyle = 'white'
      ctx.font = 'bold 28px sans-serif'
      ctx.fillText(pad(i+1),x+9,y+31)
    }
  }
  return canvas.toDataURL('image/jpeg',.86)
}

const lines = {
  casual:['随便走走，也收集了好多喜欢的瞬间。','今天的快乐，装进相册里了。'],
  minimal:['把此刻留下。','日常，自有光。'],
  travel:['一路走，一路拍，记下这段小小的旅程。','翻过相册，又沿着来路走了一遍。'],
  witty:['今日份相册超重，请大家帮忙分担。','走了很多步，最忙的还是快门。']
}
async function caption({sessionId,orderedPhotoIds,style,location,avoidText,theme}) {
  const photos = orderedPhotoIds.map(id=>sessions.get(sessionId)[id])
  const prefix = [location,theme].filter(Boolean).join(' · ')
  const choices = lines[style].map(s=>prefix?prefix+'｜'+s:s)
  return {text:choices.find(s=>s!==avoidText),style,contactSheetUrl:await sheet(photos),seconds:.62}
}

export function rank(p, others, similarityMatrix) {
  let redundancyPenalty = 0
  if (similarityMatrix && similarityMatrix[p.id]) {
    for (const o of others) {
      const sim = similarityMatrix[p.id]?.[o.id] ?? 0
      if (sim > redundancyPenalty) redundancyPenalty = sim
    }
    redundancyPenalty = Math.max(0, redundancyPenalty)
  } else {
    redundancyPenalty = others.some(o=>o.burstGroupId===p.burstGroupId)?1:
      others.some(o=>o.category===p.category)?.24:.06
  }
  const finalScore = .45*p.themeScore+.55*p.qualityScore-.35*redundancyPenalty-.25*p.excludePenalty
  return {...p,redundancyPenalty,finalScore}
}
export const portraits = list=>list.filter(p=>p.category==='portrait').length

async function curate(q) {
  const list = albums.get(q.sessionId).filter(p=>q.photoIds.includes(p.id)).map(p=>{
    const sunset = q.sessionId==='sample' && ['g_09','g_13'].includes(p.burstGroupId)
    const tags = labels[p.category]+(sunset?'日落夕阳晚霞':p.category==='landscape'?'海边海景':'')
    const preferred = /美食/.test(q.theme)?'food':/城市|街/.test(q.theme)?'street':'landscape'
    // Keep alternative streets available for the seaside replacement demo.
    const inland = q.sessionId==='sample' && preferred==='landscape' &&
      p.category==='street' && p.burstGroupId!=='g_08'
    const themeScore = Math.max(0,p.sharpness-(preferred===p.category?0:.16)-
      (Number(p.id.slice(2))%4)*.035-(inland?.24:0))
    const excludePenalty = +q.exclude.split(/[，、,\s]+/).some(w=>w&&tags.includes(w))
    return {...p,themeScore,excludePenalty}
  })
  const scores = list.map(p=>p.themeScore)
  const min = Math.min(...scores), range = Math.max(...scores)-min
  if (range) for (const p of list) p.themeScore = (p.themeScore-min)/range
  const photos = Object.fromEntries(list.map(p=>[p.id,p]))
  sessions.set(q.sessionId,photos)
  const groups = new Map()
  for (const p of list) {
    if (!groups.has(p.burstGroupId)) groups.set(p.burstGroupId,[])
    groups.get(p.burstGroupId).push(p)
  }
  const burstGroups = Array.from(groups,([groupId,members],i)=>{
    for (const p of members) p.burstSize = members.length
    return {groupId,representativeId:members[0].id,memberIds:members.map(p=>p.id),maxSimilarity:members.length>1?.987-i*.003:0}
  })
  const pool = burstGroups.map(g=>photos[g.representativeId]).filter(p=>p.sharpness>.2&&!p.excludePenalty)
  if (!pool.length) pool.push(list[0])
  const targetCount = q.targetCount || sizes.find(n=>n<=pool.length)
  const recommendedCount = sizes.find(n=>n<=Math.min(targetCount,pool.length))
  const warnings = []
  if (recommendedCount<targetCount) warnings.push({code:'INSUFFICIENT_SCENES',message:'当前仅检测到 '+pool.length+' 组可用独立场景',suggestedAction:{label:'切换为 '+recommendedCount+' 宫格',targetCount:recommendedCount}})
  const locked = q.lockedSlots.filter(s=>s.slotIndex<recommendedCount && photos[s.photoId])
  const chosen = locked.map(s=>photos[s.photoId])
  const quota = Math.max(portraits(chosen),Math.min(q.portraitQuota,recommendedCount,portraits(pool)))
  while (chosen.length<recommendedCount) {
    const available = pool.filter(p=>!chosen.some(o=>o.burstGroupId===p.burstGroupId))
      .map(p=>rank(p,chosen)).sort((a,b)=>b.finalScore-a.finalScore)
    const needPortrait = portraits(chosen)<quota
    chosen.push(available.find(p=>(p.category==='portrait')===needPortrait)||available[0])
  }
  const count = portraits(chosen)
  if (count!==q.portraitQuota) warnings.push({
    code:portraits(locked.map(s=>photos[s.photoId]))>q.portraitQuota?'LOCKED_EXCEEDS_QUOTA':'INSUFFICIENT_PORTRAITS',
    message:'人像配额 '+q.portraitQuota+' 张，当前可排 '+count+' 张',suggestedAction:{label:'调整为 '+count+' 张',portraitQuota:count}
  })
  const free = chosen.filter(p=>!locked.some(s=>s.photoId===p.id))
  const center = recommendedCount===9&&!locked.some(s=>s.slotIndex===4) ?
    free.splice(Math.max(0,free.findIndex(p=>p.id==='p_04')),1)[0]:null
  free.sort((a,b)=>a.id.localeCompare(b.id))
  const slots = chosen.map((_,slotIndex)=>{
    const fixed = locked.find(s=>s.slotIndex===slotIndex)
    const isCenter = recommendedCount===9&&slotIndex===4
    const photoId = fixed?.photoId || (isCenter?center:free.shift()).id
    return {slotIndex,photoId,locked:!!fixed,isCenter}
  })
  for (const p of list) photos[p.id] = rank(p,chosen.filter(o=>o.id!==p.id))
  const first = await caption({...q,orderedPhotoIds:slots.map(s=>s.photoId)})
  return {sessionId:q.sessionId,targetCount,recommendedCount,warnings,slots,photos,burstGroups,caption:first,
    timings:{embedSeconds:.38,decideSeconds:.84,generateSeconds:first.seconds}}
}

function candidates({sessionId,currentSlots,slotIndex,filterCategory,includeBurstGroup}) {
  const photos = sessions.get(sessionId)
  const current = photos[currentSlots[slotIndex].photoId]
  const others = currentSlots.filter(s=>s.slotIndex!==slotIndex).map(s=>photos[s.photoId])
  const result = Object.values(photos).filter(p=>p.id!==current.id && p.sharpness>.2 &&
    !others.some(o=>o.burstGroupId===p.burstGroupId) &&
    (!filterCategory||p.category===filterCategory) &&
    (includeBurstGroup?p.burstGroupId===current.burstGroupId:!p.excludePenalty))
    .map(p=>rank(p,others)).sort((a,b)=>b.finalScore-a.finalScore)
  const unique = result.filter((p,i)=>result.findIndex(x=>x.burstGroupId===p.burstGroupId)===i)
  const sorted = [...unique,...result.filter(p=>!unique.includes(p))]
  return {candidates:sorted.slice(0,3),warning:result.length?'':'没有符合条件的候选照片'}
}

async function curateSSE(q, signal, onProgress) {
  const {jobId} = await request('curate', q, null, signal)
  if (signal?.aborted) {
    fetch('/api/curate/'+encodeURIComponent(jobId)+'/cancel', {method:'POST'}).catch(()=>{})
    throw new DOMException('已取消当前选片任务', 'AbortError')
  }
  return new Promise((resolve, reject) => {
    const es = new EventSource('/api/curate/'+encodeURIComponent(jobId)+'/events')
    let settled = false
    const cleanup = () => {
      es.close()
      signal?.removeEventListener('abort', onAbort)
    }
    const onAbort = () => {
      if (settled) return
      settled = true
      cleanup()
      fetch('/api/curate/'+encodeURIComponent(jobId)+'/cancel', {method:'POST'}).catch(()=>{})
      reject(new DOMException('已取消当前选片任务', 'AbortError'))
    }
    signal?.addEventListener('abort', onAbort, {once:true})
    es.addEventListener('progress', e => {
      if (settled) return
      try { onProgress?.(JSON.parse(e.data)) } catch {}
    })
    es.addEventListener('result', e => {
      if (settled) return
      settled = true
      cleanup()
      resolve(JSON.parse(e.data))
    })
    es.addEventListener('cancelled', () => {
      if (settled) return
      settled = true
      cleanup()
      reject(new DOMException('已取消当前选片任务', 'AbortError'))
    })
    es.addEventListener('error', e => {
      if (settled) return
      settled = true
      cleanup()
      let msg = '选片进度流中断'
      if (e.data) {
        try { msg = JSON.parse(e.data)?.message || msg } catch {}
      }
      reject(Error(msg))
    })
  })
}

export const api = {
  isStaticMock: () => mock,
  async status() {
    const local = ()=>({mode:'mock',model:'Mock',device:'Browser',resident:true})
    if (mock) return local()
    try { return await request('status',null,local) }
    catch { mock=true; return local() }
  },
  sample:()=>request('albums/sample',null,sample),
  upload(files) {
    const form = new FormData()
    for (const file of files) form.append('files',file)
    return request('photos/upload',form,()=>upload(files))
  },
  curate:(q,signal,onProgress)=>mock ? curate(q) : curateSSE(q,signal,onProgress),
  candidates:q=>request('slot/candidates',q,()=>candidates(q)),
  updateCategory({sessionId,photoId,category}) {
    return request(
      `sessions/${encodeURIComponent(sessionId)}/photos/${encodeURIComponent(photoId)}/category`,
      {category},
      ()=>{
        const map = sessions.get(sessionId)
        if (map?.[photoId]) map[photoId] = {...map[photoId],category,categorySource:'manual'}
        return {ok:true,photoId,category,categorySource:'manual'}
      }
    )
  },
  caption:q=>request('caption/regenerate',q,()=>caption(q)),
  export:q=>request('export',q,async()=>{
    // Export originals even if a later selection was cancelled mid-run.
    const album = albums.get(q.sessionId)
    const photos = q.orderedPhotoIds.map(id=>album.find(p=>p.id===id))
    const referenceUrl = await sheet(photos,true)
    const entries = []
    for (const [i,p] of photos.entries()) entries.push([pad(i+1)+'_'+p.filename,await (await fetch(p.fullUrl)).blob()])
    entries.push(['reference.jpg',await (await fetch(referenceUrl)).blob()],['caption.txt',new Blob([q.caption])])
    return {zip:await pack(entries),referenceUrl}
  })
}
