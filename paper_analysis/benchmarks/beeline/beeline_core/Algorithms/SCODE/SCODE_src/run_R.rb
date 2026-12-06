#!/usr/bin/ruby

fdata = ARGV[0]
ftime = ARGV[1]
dir = ARGV[2]
tfnum = ARGV[3]
pnum = ARGV[4]
cnum = ARGV[5]
maxite = ARGV[6]
repnum = ARGV[7].to_i
seed = ARGV[8]    # [2026-12-02] optional random seed: repeat i runs SCODE.R with seed + i (none = unseeded, as in the original)

system("mkdir #{dir}")
for i in 1..repnum
	# system("Rscript SCODE.R #{fdata} #{ftime} #{dir}/out_#{i} #{tfnum} #{pnum} #{cnum} #{maxite}")   # [2026-12-02 replaced: + seed]
	system("Rscript SCODE.R #{fdata} #{ftime} #{dir}/out_#{i} #{tfnum} #{pnum} #{cnum} #{maxite} #{seed.nil? ? '' : seed.to_i + i}")
end
system("Rscript averageA.R #{dir} #{repnum}")
