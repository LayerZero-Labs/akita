use magnetar_core::{catalog, interfaces::*, proof_profile::{TrustedStatement, SharedContext}};
struct Program(Vec<u32>, ProgramId);
impl ProgramView for Program { fn program_id(&self)->ProgramId{self.1} fn instruction_words(&self)->&[u32]{&self.0} }
struct Statement{p:Program, input:[u8;128], memory:Vec<PublicMemoryWord>,binding:StatementBinding}
impl PublicStatementView for Statement {type Program=Program;fn program(&self)->&Program{&self.p} fn public_input(&self)->&[u8]{&self.input} fn public_output(&self)->u64{0x123456789abcdef0} fn initial_memory(&self)->&[PublicMemoryWord]{&self.memory} fn binding(&self)->StatementBinding{self.binding}}
fn main()->Result<(),Box<dyn std::error::Error>>{
 let out=std::path::PathBuf::from(std::env::args().nth(1).ok_or("output dir")?);std::fs::create_dir_all(&out)?;
 let binding=StatementBinding {statement:StatementId::from_bytes([1;32]),program:ProgramId::from_bytes([2;32]),source:SourceId::from_bytes([3;32]),profile:catalog::PROFILE_ID,descriptor:catalog::DESCRIPTOR_ID,catalog:catalog::CATALOG_ID,setup:catalog::SETUP_ID,layout:catalog::LAYOUT_ID};
 let cases=[vec![],vec![PublicMemoryWord{byte_address:0xfedcba9876543210,value:0x8877665544332211}],(0..1024).map(|i|PublicMemoryWord{byte_address:0x1100+8*i,value:0xdeadbeef00000001+i}).collect()];
 for (n,memory) in cases.into_iter().enumerate(){let s=Statement{p:Program(vec![0x00000013;16384],binding.program),input:[0xa5;128],memory,binding}; let trusted=TrustedStatement::new(&s,&[0;4096])?;let shared=SharedContext::new(&trusted,&[0;2048])?;std::fs::write(out.join(format!("header-{n}.bin")),shared.header())?;println!("header-{n}:{} bytes {} entries",shared.header().len(),s.memory.len());}
 Ok(())
}
