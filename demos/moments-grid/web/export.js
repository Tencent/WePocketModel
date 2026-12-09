// ZIP STORE keeps JPEGs and original local files byte-for-byte intact.
const table = Uint32Array.from({length:256},(_,value)=>{
  for (let i=0;i<8;i++) value = (value>>>1) ^ (value&1 ? 0xedb88320 : 0)
  return value
})

export async function pack(entries) {
  const files = [], directory = []
  let offset = 0, size = 0
  for (const [filename,blob] of entries) {
    const name = new TextEncoder().encode(filename)
    let crc = -1
    for (const byte of new Uint8Array(await blob.arrayBuffer())) crc = table[(crc^byte)&255] ^ (crc>>>8)
    const local = new DataView(new ArrayBuffer(30))
    local.setUint32(0,0x04034b50,true)
    local.setUint16(4,20,true)
    local.setUint16(6,0x800,true)
    local.setUint16(12,33,true)
    local.setUint32(14,~crc,true)
    local.setUint32(18,blob.size,true)
    local.setUint32(22,blob.size,true)
    local.setUint16(26,name.length,true)
    files.push(local,name,blob)
    const record = new DataView(new ArrayBuffer(46))
    record.setUint32(0,0x02014b50,true)
    record.setUint16(4,20,true)
    new Uint8Array(record.buffer,6,26).set(new Uint8Array(local.buffer,4))
    record.setUint32(42,offset,true)
    directory.push(record,name)
    size += 46+name.length
    offset += 30+name.length+blob.size
  }
  const end = new DataView(new ArrayBuffer(22))
  end.setUint32(0,0x06054b50,true)
  end.setUint16(8,entries.length,true)
  end.setUint16(10,entries.length,true)
  end.setUint32(12,size,true)
  end.setUint32(16,offset,true)
  return new Blob([...files,...directory,end],{type:'application/zip'})
}
