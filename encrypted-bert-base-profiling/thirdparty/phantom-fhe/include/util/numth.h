#pragma once
// Compatibility forwarder: upstream v2.1 moved host-side headers from
// include/util/ to include/host/. OBELISK code written against the legacy
// baseline includes "util/numth.h" (phantom::arith::naf). Keep that path
// working without touching consumers.
#include "host/numth.h"
