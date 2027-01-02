const assert=require("node:assert/strict");
const {ruler,scale}=require("./visuals.js");
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-8, String(a)+" vs "+b);
for(let ai=10;ai<=99;ai++)for(let bi=10;bi<=99;bi++){
 const a=ai/10,b=bi/10,r=ruler(a,b);
 close(r.aligned,scale(a));
 close(r.read,scale(r.mantissa));
 close(r.mantissa*10**r.decade,a*b);
 assert.ok(r.mantissa>=1-1e-10&&r.mantissa<=10+1e-10);
 assert.ok(r.read>=56-1e-8&&r.read<=504+1e-8);
}
const normal=ruler(2,3),overflow=ruler(7,8);
assert.equal(normal.index,1);assert.equal(normal.mantissa,6);
assert.equal(overflow.index,10);close(overflow.mantissa,5.6);assert.equal(overflow.product,56);
for(const value of [0,10,NaN,Infinity,-2])assert.throws(()=>ruler(value,2));
console.log("8100 valid multiplier pairs, 5 invalid, exact scale alignment PASS");
