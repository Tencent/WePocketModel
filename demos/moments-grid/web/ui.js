import {labels,styles} from './api.js'

const paths = {
  search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5',
  plus:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM7.5 12h9M12 7.5v9',
  moments:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 2l-6 10M3.34 7l6 10M3.34 17h12M12 22l6-10M20.66 17l-6-10M20.66 7h-12',
  video:'M12 12C6 5 2 8 2 12s4 7 10 0 10-4 10 0-4 7-10 0Z',
  live:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0Z',
  scan:'M3 7V5q0-2 2-2h2m10 0h2q2 0 2 2v2m0 10v2q0 2-2 2h-2M7 21H5q-2 0-2-2v-2M7 12h10',
  music:'M9 17V5l12-2v12M9 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0M21 15a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  spark:'M12 2l2 8 8 2-8 2-2 8-2-8-8-2 8-2ZM20 2v4m-2-2h4M6 20a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  game:'M7 5h10q4 0 4.5 5l.5 6q0 5-5 2l-2-2H9l-2 2q-5 3-5-2l.5-6Q3 5 7 5Z',
  chat:'M3 22V4q0-2 2-2h15q2 0 2 2v12q0 2-2 2H8Z',
  profile:'M16 6a4 4 0 1 1-8 0 4 4 0 1 1 8 0ZM5 21v-2q0-5 7-5t7 5v2',
  camera:'M3 7h4l2-3h6l2 3h4v13H3z M16 13a4 4 0 1 1-8 0 4 4 0 0 1 8 0',
  back:'M15 4l-8 8 8 8', next:'M9 5l7 7-7 7',
  grid:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  photo:'M3 4h18v16H3z M3 17l6-6 4 4 3-3 5 5 M16 8h.5',
  lock:'M5 10h14v11H5z M8 10V7a4 4 0 1 1 8 0v3 M12 14v3',
  layers:'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
  pulse:'M1 13h6l3-10 4 18 3-8h6',
  pin:'M12 22S4 14 4 10a8 8 0 1 1 16 0c0 4-8 12-8 12 M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  users:'M14 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M2 21a8 7 0 0 1 16 0 M17 5q6 3 0 7 M18 15q4 1 4 6',
  download:'M12 2v13m-5-5 5 5 5-5 M3 15v6h18v-6',
  copy:'M8 8h12v13H8z M4 16V3h12',
  undo:'M4 10h10a5 5 0 0 1 0 10H9 M9 5l-5 5 5 5',
  zoom:'M15 9a6 6 0 1 1-12 0 6 6 0 1 1 12 0 M14 14l7 7 M6 9h6 M9 6v6'
}
function icon(name) {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`
}
function esc(value) {
  return String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;')
}
function btn(action,label,cls='',attrs='') {
  return `<button data-action="${action}" class="${cls}" ${attrs}>${label}</button>`
}
function img(p) {
  return `<img draggable="false" src="${esc(p.thumbUrl)}" alt="${labels[p.category]}">`
}
function grid(list,action,slots) {
  return `<div class="grid n${list.length}">${list.map((p,i)=>{
    const slot = slots?.[i]
    return btn(action+':'+i,img(p)+(slot?`<em>${i+1}</em>${slot.isCenter?'<small>C 位</small>':''}${slot.locked?icon('lock'):''}`:''),slot?.locked?'locked':'',slot?`data-slot="${i}"`:'')
  }).join('')}</div>`
}
const tabs = ['Embed','Decide','Generate']
function groupsHTML(r) {
  return r.burstGroups.filter(g=>g.memberIds.length>1).map(g=>`<div class="group">
    <b>${labels[r.photos[g.representativeId].category]}连拍<small>折叠 ${g.memberIds.length-1} 张</small></b>
    <div>${g.memberIds.map(id=>img(r.photos[id])).join('')}</div>
    <strong>${g.maxSimilarity.toFixed(3)}<small>相似度</small></strong></div>`).join('') || '<p>没有相似连拍</p>'
}
function inspect(r,tab,index) {
  if (!r || !r.slots?.length) {
    return `<div class="ready"><b>准备就绪</b><p>点击左侧相机「WePM 智能选片」或上方快捷场景开始，即可实时透视 Embed 向量聚类、Decide 分类打分与 Generate 联系表配文。</p></div>`
  }
  const slot = r.slots[index] || r.slots[0]
  const p = r.photos[slot.photoId]
  if (tab===0) {
    const photos = Object.values(r.photos)
    const bins = Array(20).fill(0)
    photos.forEach(p=>bins[Math.min(19,Math.floor(p.themeScore*20))]++)
    const peak = Math.max(1,...bins)
    return `<div class="meta">1024-dim L2 · ${r.timings.embedSeconds} s <span>${photos.length} 张 → ${r.burstGroups.length} 组独立场景</span></div>
      <div class="groups">${groupsHTML(r)}</div>
      <div class="meta">主题分分布 <span>0 – 1</span></div>
      <div class="hist">${bins.map(n=>`<i title="${n} 张" style="height:${2+34*n/peak}px"></i>`).join('')}</div>`
  }
  if (tab===1) {
    const parts = [['主题分',.45,p.themeScore],['评分',.55,p.qualityScore],['重复度',-.35,p.redundancyPenalty||0],['排除惩罚',-.25,p.excludePenalty]]
    return `<div class="group">${img(p)}<b>第 ${slot.slotIndex+1} 格 · ${labels[p.category]}<small>${{manual:'手动修正',embedding:'向量零样本高置信',decision_choice:'J-slot choice 复核'}[p.categorySource]}</small></b><span>${r.timings.decideSeconds} s</span></div>
    <div class="meta">score · 档位概率</div>
    <div class="bars">${p.scoreProbs.map((v,i)=>`<div>${(v*100).toFixed(0)}%<i style="height:${2+v*75}px"></i>${i}</div>`).join('')}</div>
    <div class="meta">候选分 <b>${p.finalScore?.toFixed(3)??'—'}</b></div>
    ${parts.map(([name,w,v])=>`<div class="part">${name}<meter max="1" value="${v}"></meter>${w>0?'+':''}${w} × ${v.toFixed(2)}</div>`).join('')}`
  }
  return `<div class="meta">联系表 · ${styles[r.caption.style]} <span>${r.caption.seconds} s</span></div>
  <img class="contact" src="${esc(r.caption.contactSheetUrl)}" alt="联系表"><p>${esc(r.caption.text)}</p>`
}
function panel(r,tab,index,status) {
  const scenarios = [
    ['photo','海边周末','24 张选 9 格 · 2 张人像 · 避开日落'],
    ['lock','锁定 C 位合照','将右上角单格换成街景'],
    ['layers','独立场景不足','仅 6 组场景 · 推荐 6 宫格']
  ]
  const badge = status.mode==='mock'
    ? (status.device==='Mock CPU' ? 'Mock 服务模式' : 'Mock 演示模式')
    : esc(status.model + (status.device ? ' · ' + status.device : ''))
  const disabled = r ? '' : 'disabled'
  return `<header><i>${icon('grid')}</i><div><h1>WePM Moments Grid</h1><small>${badge}</small></div></header>
    <p>连拍聚类、多约束选片、九宫格排布与联系表配文</p>
    <section><h2>快捷演示场景</h2>${scenarios.map(([ic,title,sub],i)=>btn('demo:'+i,`${icon(ic)}<b>${title}<small>${sub}</small></b>${icon('next')}`,'scene')).join('')}</section>
    <section><h2>${icon('pulse')}实时推理透视</h2>
    <div class="tabs">${tabs.map((t,i)=>btn('tab:'+i,t,tab===i?'active':'')).join('')}</div>
    ${inspect(r,tab,index)}
    <footer>${btn('copy',icon('copy')+'复制配文','',disabled)}${btn('export',icon('download')+'导出顺序原图包','green',disabled)}</footer></section>`
}

function discover(gamePhoto) {
  const groups = [
    [['moments','朋友圈']],
    [['video','视频号'],['live','直播','总台央视新闻频道正在播出','<span>CCTV</span>']],
    [['scan','扫一扫'],['music','听一听']],
    [['spark','看一看'],['search','搜一搜']],
    [['pin','附近的人']],
    [['game','游戏','十周年回归福利升级',img(gamePhoto)]]
  ]
  function row([symbol,title,summary,preview]) {
    const sample = summary ? `<small>${summary}</small><i>${preview}</i>` : ''
    const content = `${icon(symbol)}${title}${sample}${icon('next')}`
    return symbol==='moments' ? btn('feed',content,'discover-row moments') :
      `<div class="discover-row ${symbol}">${content}</div>`
  }
  const tabs = [['chat','微信'],['users','通讯录'],['live','发现'],['profile','我']]
  return `<nav><b>发现</b><span>${icon('search')}${icon('plus')}</span></nav>
    <div class="scroll">${groups.map(group=>`<section>${group.map(row).join('')}</section>`).join('')}</div>
    <div class="discover-tabs">${tabs.map(([symbol,title])=>`<div>${icon(symbol)}${title}</div>`).join('')}</div>`
}

export {btn,esc,img,grid,icon,panel,groupsHTML,tabs,discover}
