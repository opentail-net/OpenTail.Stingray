global using System;
global using System.Collections.Generic;
global using System.IO;
global using System.Linq;
global using System.Threading;
global using System.Threading.Tasks;
global using System.Runtime.Intrinsics.X86;
global using System.Runtime.Intrinsics;
global using System.Runtime.InteropServices;
global using System.Runtime.CompilerServices;
global using OpenTail.Stingray.Core;
// Every plain Parallel loop keeps to the thread limit the user set.
global using Parallel = OpenTail.Stingray.Cpu.LimitedParallel;
