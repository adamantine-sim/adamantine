attrs @ { callPackage, fetchFromGitHub, ... }:

callPackage ./common.nix (
  rec {
    version = "9.8.0";
    src = fetchFromGitHub {
      owner = "dealii";
      repo  = "dealii";
      rev   = "v${version}";
      hash  = "sha256-TivjhIy2IVcyQqS42d7Tnp2pFnrD0UWa9RLgRHUnIFc=";
    };
  } // attrs
)
