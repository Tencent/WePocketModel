import {api,styles,labels,sizes,portraits,rank,sheet} from './api.js'
import {btn,esc,img,grid,icon,panel,groupsHTML,tabs,discover} from './ui.js'

const $ = selector=>document.querySelector(selector)
const screen=$('#screen'), modal=$('#modal'), light=$('#light')
const status=await api.status()
const sample=await api.sample()
const photos=sample.photos
const themes=['海边周末，风景为主','城市咖啡漫步','美食打卡']
const defaults=()=>({sessionId:'sample',photoIds:photos.map(p=>p.id),theme:themes[0],exclude:'日落',targetCount:9,portraitQuota:2,lockedSlots:[],style:'casual',location:''})
let album=sample, q=defaults(), categoryOverrides={}
let result=null
let route, tab=0, index=0, undo=[], dirty=false, notice=false, privacy='公开'
let run, preview, timer, revision=0, candidates=[], pending
const ordered=()=>result?result.slots.map(s=>result.photos[s.photoId]):[]
const order=()=>result?{sessionId:result.sessionId,orderedPhotoIds:result.slots.map(s=>s.photoId)}:null
const posts=[
  ['林小满',1,'吹吹海风，走走停停。\n把周末过成了一场小旅行 🌊',[2,4,1,9,0,7,6,15,8],'青岛 · 小麦岛','14分钟前'],
  ['周川',10,'今天也有好好吃饭 🍜',[5,9,13,15],'','36分钟前'],
  ['阿禾',3,'沿着海岸线散步。',[12],'','1小时前'],
  ['小夏',4,'在街角等一辆电车',[7,11,15,4,2,6],'','昨天']
].map(([name,avatar,text,ids,location,time])=>({name,avatar:photos[avatar],text,photos:ids.map(i=>photos[i]),location,time,comments:[]}))
const me={name:'阿辰',avatar:photos[10]}
let cover=0
function toast(text) {
  clearTimeout(timer)
  $('output').textContent=text
  timer=setTimeout(()=>$('output').textContent='',2200)
}
function inspect() {
  $('aside').innerHTML=panel(result,tab,index,status)
}
function close() {
  modal.innerHTML=''
  light.innerHTML=''
}
function drawer(html,id='') {
  modal.innerHTML=`<section id="${id}">${html}</section>`
}
function show(list,i) {
  preview=list
  light.innerHTML=`<div>${i+1} / ${list.length}</div>${btn('dark',`<img src="${esc(list[i].fullUrl)}" alt="关闭大图">`)}
    ${list.length>1?btn('view:'+((i+list.length-1)%list.length),icon('back'),'prev')+btn('view:'+((i+1)%list.length),icon('next'),'next'):''}`
}
const cancel=()=>btn('feed','取消')
function feed() {
  return `<nav>${btn('discover',icon('back'),'','aria-label="发现"')}<b>朋友圈</b>${btn('camera',icon('camera'),'','aria-label="相机"')}</nav>
    <div class="scroll"><div class="cover" data-action="cover" style="background-image:url(${photos[cover].fullUrl})"><strong>${me.name}${img(me.avatar)}</strong></div>
    ${posts.map((p,i)=>`<article>${img(p.avatar)}<div><b>${p.name}</b><div class="text">${esc(p.text)}</div>
    ${grid(p.photos,'post:'+i)}<small>${esc(p.location)}</small>
    <div class="time">${p.time}${btn('more:'+i,'••')}<div hidden>${btn('like:'+i,p.liked?'取消赞':'♡ 赞')}${btn('comment:'+i,'评论')}</div></div>
    ${p.liked?'<div class="reply">♡ 阿辰</div>':''}${p.comments.map(c=>`<div class="reply">阿辰：${esc(c)}</div>`).join('')}</div></article>`).join('')}</div>`
}
function selection() {
  const all=q.photoIds.length===album.photos.length
  return `<nav>${cancel()}${btn('source',esc(album.albumName)+' ('+album.photos.length+') ▾')}${btn('all',all?'清空':'全选')}</nav>
  <div class="scroll album-scroll"><div class="album">${album.photos.map((p,i)=>`<div>${btn('preview:'+i,img(p))}${btn('toggle:'+i,q.photoIds.includes(p.id)?'✓':'','check','aria-label="勾选照片"')}</div>`).join('')}</div></div>
  <section class="intent"><input id="theme" placeholder="输入主题，如：海边周末，风景为主" value="${esc(q.theme)}">
    <div class="chips">${themes.map((t,i)=>btn('theme:'+i,t,q.theme===t?'on':'')).join('')}</div>
    <div class="row"><select id="size" aria-label="目标格数">${[0,...sizes].map(n=>`<option value="${n}" ${q.targetCount===n?'selected':''}>${n?n+'格':'自动'}</option>`).join('')}</select>
    人像 ${btn('step:-1','−')} ${q.portraitQuota} ${btn('step:1','+')}<input id="exclude" placeholder="避开，如：日落" aria-label="避开词" value="${esc(q.exclude)}"></div>
    <div class="row"><small>已选 ${q.photoIds.length} 张 · 本地离线处理</small>${btn('start','智能选片','green',q.photoIds.length?'':'disabled')}</div></section>`
}
function compose() {
  const list=ordered(), count=portraits(list)
  const missing=result.warnings.find(w=>w.code==='INSUFFICIENT_SCENES')
  const fixed=portraits(list.filter((_,i)=>result.slots[i].locked))
  const quota=fixed>q.portraitQuota?'已锁定 '+fixed+' 张人像，超出当前设定':'当前人像数与设定不符'
  return `<nav>${cancel()}<div>${btn('undo',icon('undo'),'','aria-label="撤销" '+(undo.length?'':'disabled'))}${btn('publish','发表','green')}</div></nav>
  <div class="scroll editor"><textarea placeholder="这一刻的想法..." rows="2">${esc(result.caption.text)}</textarea>
  ${notice?`<div class="warn">图片已调整，可点击「换一句」重新匹配配文 ${btn('dismiss','×')}</div>`:''}
  <div class="chips">${Object.entries(styles).map(([id,label])=>btn('style:'+id,label,result.caption.style===id?'on':'')).join('')}${btn('again','✨ 换一句')}</div>
  ${grid(list,'slot',result.slots)}
  <small>${btn('bursts','已折叠 '+result.burstGroups.filter(g=>g.memberIds.length>1).length+' 组连拍')} · 含 ${count} 张人像 · 点击任意格可锁定或替换</small>
  ${missing?`<div class="warn">${esc(missing.message)}<br>${btn('accept',esc(missing.suggestedAction.label))} ${btn('expand','展开连拍补选')}</div>`:''}
  ${count!==q.portraitQuota?`<div class="warn">${quota} (${q.portraitQuota}) ${btn('quota','调整为 '+count+' 张')}</div>`:''}
  ${[['pin','所在位置',q.location||'不显示位置','location'],['users','谁可以看',privacy,'privacy'],['download','导出真实发圈包','复制文案 + 导出原图','export']].map(([ic,name,value,action])=>btn(action,`${icon(ic)}${name}<small>${esc(value)}</small>${icon('next')}`,'item')).join('')}</div>`
}
function render(next=route) {
  const moved=route!==next
  const top=moved?0:$('.scroll')?.scrollTop||0
  route=next
  screen.className=route
  screen.innerHTML=({
    'moments-feed':feed,
    'discover':()=>discover(photos[12]),
    'wepm-select':selection,
    'wepm-compose':compose,
    'wepm-running':()=>`<section class="progress"><h2>正在智能选片</h2><progress max="3" value=".4"></progress>
    ${['识别连拍与独立场景','评估构图与主题适合度','排布联系表并生成配文'].map((t,i)=>`<p>${tabs[i]} · ${t}</p>`).join('')}${btn('stop','取消')}</section>`
  })[route]()
  if ($('.scroll')) $('.scroll').scrollTop=top
  if (moved) screen.animate([{transform:'translateX('+(route==='moments-feed'?'-25':'100')+'%)'},{transform:'none'}],{duration:240,easing:'cubic-bezier(.22,1,.36,1)'})
  inspect()
}

const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms))
async function start(demo) {
  run?.abort()
  const controller=run=new AbortController()
  close()
  tab=0
  render('wepm-running')
  const payload={...q,categoryOverrides}
  const previous=result
  controller.signal.addEventListener('abort',()=>{
    result=previous
    index=0
    tab=0
  },{once:true})

  let response
  if (api.isStaticMock()) {
    ;[response]=await Promise.all([api.curate(payload,controller.signal),delay(550)])
    if (controller.signal.aborted) return
    result=response
    index=0
    undo=[]
    dirty=notice=false
    privacy='公开'
    revision++
    for (let i=0;i<3;i++) {
      $('.progress p:nth-of-type('+(i+1)+')').textContent='✓ '+tabs[i]+' · '+[q.photoIds.length+' 张折叠为 '+result.burstGroups.length+' 组','完成分类打分','配文已生成'][i]
      $('progress').value=i+1
      tab=Math.min(2,i+1)
      inspect()
      await delay(i===2?180:580)
      if (controller.signal.aborted) return
    }
  } else {
    const onProgress=evt=>{
      if (controller.signal.aborted || route!=='wepm-running') return
      const step=Math.max(1,Math.min(3,evt.step||1))
      const ratio=evt.total?Math.min(1,(evt.current||0)/evt.total):0
      const bar=$('progress')
      if (bar) bar.value=Math.max(0.15,(step-1)+ratio)
      for (let i=0;i<step-1;i++) {
        const line=$('.progress p:nth-of-type('+(i+1)+')')
        if (line && !line.textContent.startsWith('✓')) {
          line.textContent='✓ '+tabs[i]+' · '+['已完成向量编码'+(evt.burstCount?'（'+evt.burstCount+' 组）':''),'已完成分类打分','配文已生成'][i]
        }
      }
      const cur=$('.progress p:nth-of-type('+step+')')
      if (cur && evt.message) cur.textContent=(ratio>=1?'✓ ':'') + tabs[step-1] + ' · ' + evt.message
      tab=Math.min(2,step-1)
      inspect()
    }
    response=await api.curate(payload,controller.signal,onProgress)
    if (controller.signal.aborted) return
    result=response
    index=0
    undo=[]
    dirty=notice=false
    privacy='公开'
    revision++
    const bar=$('progress')
    if (bar) bar.value=3
  }
  run=null
  render('wepm-compose')
  if (demo===1 && result.slots.length) {
    if (result.slots[4]) result.slots[4].locked=true
    render()
    index=Math.min(2,result.slots.length-1)
    await slotDrawer('street')
  }
}
function remember() {
  undo.push({slots:structuredClone(result.slots),quota:q.portraitQuota,photos:{...result.photos},warnings:result.warnings,target:result.targetCount})
}
async function changed() {
  const token=++revision
  close()
  const list=ordered()
  for (const p of list) result.photos[p.id]=rank(p,list.filter(o=>o!==p),result.similarityMatrix)
  notice=dirty
  tab=1
  render()
  const url=await sheet(list)
  if (revision===token) {
    result.caption.contactSheetUrl=url
    inspect()
  }
}
async function regenerate(style) {
  const token=++revision
  const button=$('[data-action="again"]')
  button.textContent='生成中…'
  try {
    const [caption]=await Promise.all([api.caption({...order(),theme:q.theme,location:q.location,style,avoidText:result.caption.text}),delay(240)])
    if (revision!==token) return
    result.caption=caption
    q.style=style
    dirty=notice=false
    tab=2
    render()
  } finally { button.textContent='✨ 换一句' }
}
async function slotDrawer(filter='') {
  tab=1
  inspect()
  const slot=result.slots[index], p=ordered()[index]
  const token=++revision
  const response=await api.candidates({sessionId:result.sessionId,slotIndex:index,currentSlots:result.slots,
    filterCategory:filter==='burst'?undefined:filter||undefined,includeBurstGroup:filter==='burst',
    portraitQuota:q.portraitQuota,categoryOverrides})
  if (token!==revision) return
  candidates=response.candidates
  const filters={'':'默认推荐',street:'换街景',portrait:'换人像',landscape:'换风景',food:'换美食',burst:'同组连拍 ('+p.burstSize+')'}
  drawer(`<div class="handle"></div><div class="detail">${btn('full',`<img src="${esc(p.fullUrl)}" alt="查看原图">`)}
    <div>第 ${index+1} 格 · <select id="category">${Object.entries(labels).map(([id,name])=>`<option value="${id}" ${id===p.category?'selected':''}>${name}</option>`).join('')}</select>
    <small>${p.takenAt?.replace('T',' ')||'拍摄时间未知'}</small>
    <small>适合度 ${(p.qualityScore*5).toFixed(1)} / 5 · 主题分 ${p.themeScore.toFixed(2)}</small>
    ${btn('lock',slot.locked?'取消锁定':'锁定此格','green')}${btn('remove','移出并补位','',slot.locked?'disabled':'')}</div></div>
    <h3>换一张</h3><div class="chips">${Object.entries(filters).map(([key,name])=>btn('filter:'+key,name,key===filter?'on':'')).join('')}</div>
    <div class="choices">${candidates.map((o,i)=>`<div>${btn('replace:'+i,img(o)+`<small>${labels[o.category]} · ${o.finalScore.toFixed(2)}</small>${o.burstGroupId===p.burstGroupId?'同组备选':'独立场景'}`,'',slot.locked?'disabled':'')}${btn('zoom:'+i,icon('zoom'),'zoom')}</div>`).join('')}</div>
    <div id="warning">${slot.locked?'此格已锁定，请先取消锁定':esc(response.warning||'')}</div>`,'slot-drawer')
}
async function replace(p,allow=false) {
  if (!p) return toast('没有可用候选')
  if (result.slots[index].locked) return
  const list=ordered()
  list[index]=p
  if (!allow && portraits(list)!==q.portraitQuota && portraits(list)!==portraits(ordered())) {
    pending=p
    $('#warning').innerHTML='替换后人像为 '+portraits(list)+' 张 '+btn('allow','放宽配额并替换')
    return
  }
  remember()
  if (allow) q.portraitQuota=portraits(list)
  result.photos[p.id]=p
  result.slots[index].photoId=p.id
  await changed()
}
function source(a) {
  const nextSession = a.sessionId || 'sample'
  if (nextSession !== q.sessionId) categoryOverrides = {}
  album=a
  q.sessionId=nextSession
  q.photoIds=a.photos.map(p=>p.id)
  close()
  render('wepm-select')
}
function accept() {
  result.targetCount=result.slots.length
  result.warnings=result.warnings.filter(w=>w.code!=='INSUFFICIENT_SCENES')
}
function extras() {
  return result.burstGroups.flatMap(g=>g.memberIds).filter(id=>!ordered().includes(result.photos[id])&&result.photos[id].burstSize>1)
}
async function action(name,arg,sub) {
  const i=Number(arg)
  switch (name) {
    case 'feed': close(); render('moments-feed'); break
    case 'discover': render('discover'); break
    case 'cover': cover=cover===0?2:cover===2?8:0; render(); break
    case 'camera':
      drawer(btn('shoot','拍摄<small>照片或视频</small>')+btn('local','从相册选择')+btn('select','WePM 智能选片<small>自动挑图 · 排九宫格 · 写配文</small>')+btn('close','取消'),'camera-sheet')
      break
    case 'shoot': toast('浏览器演示不支持调用相机，请使用下方选片功能'); break
    case 'close': close(); break
    case 'post': show(posts[i].photos,+sub); break
    case 'view': show(preview,i); break
    case 'dark': light.innerHTML=''; break
    case 'more': {
      const menu=document.querySelectorAll('.time div')[i]
      menu.hidden=!menu.hidden
      break
    }
    case 'like': posts[i].liked=!posts[i].liked; render(); break
    case 'comment': drawer(`<input id="entry" placeholder="写评论">${btn('send:'+i,'发送','green')}`); break
    case 'send':
      if ($('#entry').value.trim()) posts[i].comments.push($('#entry').value)
      close()
      render()
      break
    case 'select': q=defaults(); source(sample); break
    case 'source':
      drawer(btn('sample',esc(sample.albumName))+
        (photos.length>24?btn('life','生活精选'):'')+
        (photos.length>36?btn('commons','实拍精选 · Wikimedia Commons'):'')+
        btn('local','导入本地照片')+btn('close','取消'),'sources')
      break
    case 'life': q.theme='生活随拍'; q.exclude=''; source({...sample,albumName:'生活精选',photos:photos.slice(24,36)}); break
    case 'commons':
      q.theme='自然与旅行'
      q.exclude=''
      q.portraitQuota=0
      source({...sample,albumName:'实拍精选',photos:photos.slice(36)})
      break
    case 'sample': source(sample); break
    case 'local': $('#files').click(); break
    case 'preview': show(album.photos,i); break
    case 'toggle': {
      const id=album.photos[i].id
      q.photoIds=q.photoIds.includes(id)?q.photoIds.filter(x=>x!==id):[...q.photoIds,id]
      render()
      break
    }
    case 'all': q.photoIds=q.photoIds.length===album.photos.length?[]:album.photos.map(p=>p.id); render(); break
    case 'theme': q.theme=themes[i]; render(); break
    case 'step': q.portraitQuota=Math.max(0,Math.min(9,q.portraitQuota+i)); render(); break
    case 'demo':
      q=defaults()
      album={...sample,albumName:'海边周末样例',photos:photos.slice(0,24)}
      q.photoIds=album.photos.map(p=>p.id)
      if (i===2) q.photoIds=photos.filter((_,j)=>j<6||(j>=16&&j<22)).map(p=>p.id)
      return start(i)
    case 'start': return start()
    case 'stop': run?.abort(); run=null; render('wepm-select'); break
    case 'tab': tab=i; inspect(); break
    case 'style': return regenerate(arg)
    case 'again': return regenerate(result.caption.style)
    case 'dismiss': notice=false; render(); break
    case 'slot': index=i; return slotDrawer()
    case 'filter': return slotDrawer(arg)
    case 'full': show(ordered(),index); break
    case 'zoom': show(candidates,i); break
    case 'lock':
      remember()
      result.slots[index].locked=!result.slots[index].locked
      close()
      render()
      break
    case 'replace': return replace(candidates[i])
    case 'allow': return replace(pending,true)
    case 'remove': return replace(candidates.find(p=>p.category===ordered()[index].category)||candidates[0])
    case 'undo': {
      const last=undo.pop()
      const prevPhotos=result.photos
      result.slots=last.slots
      result.photos=last.photos
      result.warnings=last.warnings
      result.targetCount=last.target
      q.portraitQuota=last.quota
      for (const [pid, photo] of Object.entries(result.photos)) {
        if (prevPhotos[pid] && prevPhotos[pid].category !== photo.category) {
          categoryOverrides[pid] = photo.category
          api.updateCategory({sessionId:result.sessionId,photoId:pid,category:photo.category}).catch(()=>{})
        }
      }
      index=Math.min(index,result.slots.length-1)
      return changed()
    }
    case 'quota': remember(); q.portraitQuota=portraits(ordered()); render(); break
    case 'accept': remember(); accept(); render(); break
    case 'bursts': drawer('<h3>连拍分组</h3>'+groupsHTML(result)+btn('close','完成','green')); break
    case 'expand':
      drawer('<h3>选择连拍补入空位</h3><div class="choices">'+(extras().map(id=>btn('add:'+id,img(result.photos[id]))).join('')||'没有更多连拍')+'</div>'+btn('close','完成'))
      break
    case 'add':
      remember()
      result.slots.push({slotIndex:result.slots.length,photoId:arg,locked:false,isCenter:false})
      if (result.slots.length===9) result.slots[4].isCenter=true
      if (result.slots.length===result.targetCount) accept()
      return changed()
    case 'location': drawer(`<input id="entry" placeholder="输入地点" value="${esc(q.location)}">${btn('save','完成','green')}`); break
    case 'save': q.location=$('#entry').value; close(); render(); if (!dirty) return regenerate(result.caption.style); break
    case 'privacy': drawer(btn('visibility:公开','公开')+btn('visibility:私密','私密'),'sources'); break
    case 'visibility': privacy=arg; close(); render(); break
    case 'copy':
      if (!result) return toast('请先完成一次智能选片')
      try { await navigator.clipboard.writeText(result.caption.text); toast('配文已复制') }
      catch { drawer(`<textarea readonly>${esc(result.caption.text)}</textarea>长按或按 Ctrl+C 复制`); $('#modal textarea').select() }
      break
    case 'export':
      if (run) return toast('选片完成后即可导出')
      if (!result) return toast('请先完成一次智能选片')
      drawer(`<h3>导出真实发圈包</h3><img class="contact" alt="编号参考图" src="${await sheet(ordered(),true)}"><p>微信相册默认按时间倒序，按编号顺选即可。</p>${btn('copy','复制配文')} ${btn('download','下载 ZIP','green')}`)
      break
    case 'download': {
      if (!result) return toast('请先完成一次智能选片')
      const {zip}=await api.export({...order(),caption:result.caption.text})
      const link=document.createElement('a')
      link.href=URL.createObjectURL(zip)
      link.download='WePM-Moments.zip'
      link.click()
      setTimeout(()=>URL.revokeObjectURL(link.href),30000)
      break
    }
    case 'publish':
      revision++
      posts.unshift({...me,photos:ordered(),text:result.caption.text,location:q.location,time:'刚刚'+(privacy==='私密'?' · 私密':''),comments:[]})
      render('moments-feed')
      toast(innerWidth>=1024?'已发表，可在右侧导出原图与配文':'已发表')
      break
  }
}

function fail(error) {
  if (error.name==='AbortError') return
  toast(error.message)
  if (route==='wepm-running') render('wepm-select')
}
document.addEventListener('click',event=>{
  if (event.target===modal) return close()
  const button=event.target.closest('[data-action]')
  if (button) action(...button.dataset.action.split(':')).catch(fail)
})
document.addEventListener('input',({target})=>{
  if (target.matches('.editor textarea')) {
    revision++
    dirty=true
    result.caption.text=target.value
    target.style.height='auto'
    target.style.height=target.scrollHeight+'px'
    inspect()
  }
  if (['theme','exclude'].includes(target.id)) q[target.id]=target.value
  if (target.id==='size') q.targetCount=Number(target.value)||null
})
document.addEventListener('change',async({target})=>{
  try {
    if (target.id==='files'&&target.files.length) {
      const local=await api.upload([...target.files])
      target.value=''
      if (route==='moments-feed') q=defaults()
      source({...local,albumName:'本地照片'})
    }
    if (target.id==='category') {
      remember()
      const p=ordered()[index]
      categoryOverrides[p.id]=target.value
      result.photos[p.id]={...p,category:target.value,categorySource:'manual'}
      await api.updateCategory({sessionId:result.sessionId,photoId:p.id,category:target.value})
      await changed()
    }
  } catch(error) { fail(error) }
})
document.addEventListener('keydown',e=>{
  if (e.key==='Escape') {
    if (light.innerHTML) light.innerHTML=''
    else close()
  }
})
let drag
screen.addEventListener('pointerdown',e=>{
  const cell=e.target.closest('[data-slot]')
  if (!cell||cell.classList.contains('locked')) return
  drag={cell,x:e.clientX,y:e.clientY}
  cell.setPointerCapture(e.pointerId)
})
screen.addEventListener('pointermove',e=>{
  if (!drag||Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<7) return
  drag.cell.classList.add('moving')
  drag.target?.classList.remove('over')
  drag.target=document.elementFromPoint(e.clientX,e.clientY)?.closest('[data-slot]:not(.locked)')
  drag.target?.classList.add('over')
})
function endDrag(e) {
  if (!drag) return
  const {cell,target}=drag
  drag=null
  target?.classList.remove('over')
  if (!cell.classList.contains('moving')) return
  cell.classList.remove('moving')
  if (e.type==='pointercancel'||!target||target===cell) return render()
  remember()
  index=+target.dataset.slot
  const a=result.slots[cell.dataset.slot], b=result.slots[index]
  ;[a.photoId,b.photoId]=[b.photoId,a.photoId]
  changed().catch(fail)
}
screen.addEventListener('pointerup',endDrag)
screen.addEventListener('pointercancel',endDrag)
render('moments-feed')
