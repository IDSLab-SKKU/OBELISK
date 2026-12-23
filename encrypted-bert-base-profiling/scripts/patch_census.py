# patch_census.py <path to server/1_blocks/bts/src/bts.cu>
# Prints the [boot-census] rows of OBELISK_BOOT_CENSUS=1 to 9 significant digits instead of the stream's
# current precision (output format only; nothing that is computed or timed changes). Applied by
# scripts/a100_table12.sh before its rebuild; census_9digits.patch is the same change as a patch
# (patch -p1 < scripts/census_9digits.patch from the tree root).
import sys
p=sys.argv[1]; s=open(p).read()
old='''        std::cout << "\\n[boot-census] single-ct bootstraps by region (device-synced)\\n";'''
new='''        std::ios_base::fmtflags census_flags(std::cout.flags());
        std::streamsize census_prec = std::cout.precision();
        std::cout.unsetf(std::ios_base::floatfield);
        std::cout.precision(9);
        std::cout << "\\n[boot-census] single-ct bootstraps by region (device-synced)\\n";'''
old2='''        std::cout << std::flush;
    }
};
inline BootCensus& census()'''
new2='''        std::cout << std::flush;
        std::cout.flags(census_flags);
        std::cout.precision(census_prec);
    }
};
inline BootCensus& census()'''
if 'census_prec' in s: print('already patched'); sys.exit()
assert s.count(old)==1 and s.count(old2)==1
s=s.replace(old,new).replace(old2,new2); open(p,'w').write(s); print('patched',p)
