// Run after NEXT_PUBLIC_UPLOAD_MIB=4 npm run build.
import assert from 'node:assert/strict';
import {createHmac,randomBytes} from 'node:crypto';
import {createServer} from 'node:http';
import {spawn} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import {setTimeout as wait} from 'node:timers/promises';

const password = randomBytes(32).toString('base64url');
const token = randomBytes(32).toString('hex');
const proof = createHmac('sha256',token).update('lens-access:'+password).digest('hex');
const rpc = createServer(async(req,res)=>{
  let body = '';
  for await (const chunk of req) body += chunk;
  assert.equal(req.url,'/rest/v1/rpc/lens_access');
  assert.equal(req.headers.apikey,'test-key');
  const input = JSON.parse(body);
  assert.deepEqual(Object.keys(input).sort(), ['operation','proof']);
  res.end(JSON.stringify(input.proof===proof));
});
await new Promise(resolve=>rpc.listen(0,'127.0.0.1',resolve));
const base = 'http://127.0.0.1:3214';
const web = spawn(process.execPath,['.next/standalone/server.js'],{
  stdio:'inherit',env:{...process.env,PORT:'3214',HOSTNAME:'127.0.0.1',OPERIA_OCR:'embedded',
    OPERIA_API_TOKEN:token,SUPABASE_PUBLISHABLE_KEY:'test-key',SUPABASE_URL:'http://127.0.0.1:'+rpc.address().port},
});
const auth = key=>'Basic '+Buffer.from('reviewer:'+key).toString('base64');
async function call(path,body,type='application/pdf') {
  const response = await fetch(base+path,{method:body?'POST':'GET',body,
    headers:{Authorization:auth(password),'Content-Type':type,Origin:base}});
  assert.equal(response.status,200,path+' '+response.status);
  return response;
}
try {
  for(let i=0;i<50;i++) {
    if(await fetch(base).catch(()=>null)) break;
    await wait(200);
  }
  assert.equal((await fetch(base+'/review')).status,401);
  assert.equal((await fetch(base+'/api/ready',{headers:{Authorization:auth('x'.repeat(43))}})).status,401);
  await call('/review');
  await call('/api/ready');
  for(const name of ['digital','scanned']) {
    const pdf=await readFile('public/samples/'+name+'-invoice.pdf');
    assert.equal((await call('/api/preview',pdf)).headers.get('content-type'),'image/jpeg');
    const data=await (await call('/api/extract',pdf)).json();
    const {fields}=data.original;
    assert.equal(fields.total.value,'27.00');
    assert.equal(fields.invoice_number.value,'INV-1001');
    assert.equal(fields.total.evidence_box.length,4);
    const reviewed=Object.fromEntries(Object.entries(fields).map(([k,v])=>[k,{value:v.value,verified:true}]));
    for(const format of ['json','csv']) {
      const output=await call('/api/export',JSON.stringify({...data,reviewed,confirmed:true,format}),'application/json');
      assert.match(await output.text(),/27\.00/);
    }
    console.log(name,'verified',Object.values(fields).map(f=>f.value));
  }
} finally {
  web.kill();
  rpc.close();
}
