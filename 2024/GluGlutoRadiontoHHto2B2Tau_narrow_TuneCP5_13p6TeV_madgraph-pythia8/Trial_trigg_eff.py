import ROOT
import pandas as pd
import matplotlib
matplotlib.use("Agg") # issues with matplotlib on some login nodes
import matplotlib.pyplot as plt
import mplhep
import os
import time
import json
import sys
import numpy as np
import collections

ROOT.ROOT.EnableImplicitMT()
start_time = time.time()

if len(sys.argv) < 2:
    print("Usage: python script.py <input_json_file>")
    sys.exit(1)

json_file = sys.argv[1]

triggers = [
    # Di-tau Triggers
    "HLT_DoubleMediumDeepTauPFTauHPS35_L2NN_eta2p1",
    "HLT_DoubleMediumDeepTauPFTauHPS30_L2NN_eta2p1_PFJet60",
    "HLT_DoubleMediumDeepTauPFTauHPS30_L2NN_eta2p1_PFJet75",
    "HLT_DoublePNetTauhPFJet30_Medium_L2NN_eta2p3",
    "HLT_DoublePNetTauhPFJet30_Tight_L2NN_eta2p3",
    "HLT_DoublePNetTauhPFJet26_L2NN_eta2p3_PFJet60",
    "HLT_DoublePNetTauhPFJet26_L2NN_eta2p3_PFJet75",
    "HLT_AK8PFJet230_SoftDropMass40_PNetTauTau0p03",
    "HLT_AK8PFJet230_SoftDropMass40_PNetTauTau0p05",
    "HLT_AK8PFJet250_SoftDropMass40_PNetTauTau0p03",
    "HLT_AK8PFJet250_SoftDropMass40_PNetTauTau0p05",
    "HLT_AK8PFJet275_SoftDropMass40_PNetTauTau0p03",
    "HLT_AK8PFJet275_SoftDropMass40_PNetTauTau0p05",

    # Cross triggers
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet30_Medium_L2NN_eta2p3_CrossL1",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet30_Tight_L2NN_eta2p3_CrossL1",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet26_L2NN_eta2p3_CrossL1",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet26_L2NN_eta2p3_CrossL1_PFJet60",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet26_L2NN_eta2p3_CrossL1_PFJet75",

    "HLT_IsoMu24_eta2p1_PNetTauhPFJet30_Tight_eta2p3_CrossL1_ETau_Monitoring",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet30_Medium_eta2p3_CrossL1_ETau_Monitoring",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet30_Loose_eta2p3_CrossL1_ETau_Monitoring",
    "HLT_IsoMu20_eta2p1_PNetTauhPFJet27_Tight_eta2p3_CrossL1",
    "HLT_IsoMu20_eta2p1_PNetTauhPFJet27_Medium_eta2p3_CrossL1",
    "HLT_IsoMu20_eta2p1_PNetTauhPFJet27_Loose_eta2p3_CrossL1",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet20_eta2p2_SingleL1",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet45_L2NN_eta2p3_CrossL1",

    "HLT_IsoMu24_eta2p1_PFHT250_QuadPFJet25_PNet1Tauh0p50",
    "HLT_IsoMu24_eta2p1_SinglePFJet25_PNet1Tauh0p50",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet130_Loose_L2NN_eta2p3_CrossL1",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet130_Medium_L2NN_eta2p3_CrossL1",
    "HLT_IsoMu24_eta2p1_PNetTauhPFJet130_Tight_L2NN_eta2p3_CrossL1",

    "HLT_Ele24_eta2p1_WPTight_Gsf_LooseDeepTauPFTauHPS30_eta2p1_CrossL1",
    "HLT_Ele24_eta2p1_WPTight_Gsf_PNetTauhPFJet30_Tight_eta2p3_CrossL1",
    "HLT_Ele24_eta2p1_WPTight_Gsf_PNetTauhPFJet30_Medium_eta2p3_CrossL1",
    "HLT_Ele24_eta2p1_WPTight_Gsf_PNetTauhPFJet30_Loose_eta2p3_CrossL1",

    # MET No-Mu Triggers
    "HLT_PFMETNoMu120_PFMHTNoMu120_IDTight",
    "HLT_PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60",
    "HLT_PFMETNoMu130_PFMHTNoMu130_IDTight",
    "HLT_PFMETNoMu140_PFMHTNoMu140_IDTight",
    "HLT_PFMETNoMu120_PFMHTNoMu120_IDTight_FilterHF",
    "HLT_PFMETNoMu130_PFMHTNoMu130_IDTight_FilterHF",
    "HLT_PFMETNoMu140_PFMHTNoMu140_IDTight_FilterHF",

    # PNet B-tagging Triggers
    "HLT_Ele50_CaloIdVT_GsfTrkIdT_AK8PFJet220_SoftDropMass40_PNetBB0p06",
    "HLT_Ele50_CaloIdVT_GsfTrkIdT_AK8PFJet230_SoftDropMass40_PNetBB0p06",
    "HLT_Ele50_CaloIdVT_GsfTrkIdT_AK8PFJet230_SoftDropMass40_PNetBB0p10",

    "HLT_IsoMu50_AK8PFJet220_SoftDropMass40_PNetBB0p06",
    "HLT_IsoMu50_AK8PFJet230_SoftDropMass40_PNetBB0p06",
    "HLT_IsoMu50_AK8PFJet230_SoftDropMass40_PNetBB0p10",

    "HLT_AK8PFJet220_SoftDropMass40_PNetBB0p06_DoubleAK4PFJet60_30_PNet2BTagMean0p50",
    "HLT_AK8PFJet220_SoftDropMass40_PNetBB0p06_DoubleAK4PFJet60_30_PNet2BTagMean0p53",
    "HLT_AK8PFJet220_SoftDropMass40_PNetBB0p06_DoubleAK4PFJet60_30_PNet2BTagMean0p55",
    "HLT_AK8PFJet220_SoftDropMass40_PNetBB0p06_DoubleAK4PFJet60_30_PNet2BTagMean0p60",

    "HLT_AK8PFJet230_SoftDropMass40_PNetBB0p06",
    "HLT_AK8PFJet230_SoftDropMass40_PNetBB0p10",
    "HLT_AK8PFJet250_SoftDropMass40_PNetBB0p06",
    "HLT_AK8PFJet250_SoftDropMass40_PNetBB0p10",
    "HLT_AK8PFJet275_SoftDropMass40_PNetBB0p06",
    "HLT_AK8PFJet275_SoftDropMass40_PNetBB0p10",

    # Parking
    "HLT_PFHT250_QuadPFJet25_PNet1BTag0p20_PNet1Tauh0p50",
    "HLT_PFHT250_QuadPFJet30_PNet1BTag0p20_PNet1Tauh0p50",
    "HLT_PFHT280_QuadPFJet30_PNet1BTag0p20_PNet1Tauh0p50",
]

def format_scientific(val, err, sigal=3, sig_err=2):
    if val == 0 or not np.isfinite(val):
        return f"(0 ± {err:.{sig_err}g})"
    exponent = int(np.floor(np.log10(abs(val))))
    mantal = val / 10 ** exponent
    mant_err = err / 10 ** exponent
    val_str = f"{mantal:.{sigal}g}"
    err_str = f"{mant_err:.{sig_err}g}"
    return f"({val_str} ± {err_str})×10^{exponent}"

with open(json_file, 'r') as f:
    mass_map = json.load(f)

mass_map = {k: v for k, v in mass_map.items() if int(k) in [1000, 2000, 4000]}

# Counting generator-level taus and splitting them into hadronic, leptonic and ambiguous depending on their decays

ROOT.gInterpreter.Declare("""
std::tuple<int, int, int, int, int, int> classify_taus_full(
    const ROOT::VecOps::RVec<int>& pdgId,
    const ROOT::VecOps::RVec<unsigned int>& statusFlags,
    const ROOT::VecOps::RVec<int>& genPartIdxMother) {

    int nGenTaus = 0, nLeptonicTaus = 0, nHadronicTaus = 0, nFromTauMu = 0, nFromTauEle = 0, nAmbiguous = 0;
    std::vector<int> tau_indices;

    for (size_t i = 0; i < pdgId.size(); ++i) {
        if (std::abs(pdgId[i]) == 15 && (statusFlags[i] & 1)) {
            tau_indices.push_back(i);
            ++nGenTaus;
        }
    }

    for (auto tau_idx : tau_indices) {
        bool has_muon = false, has_elec = false;
        for (size_t i = 0; i < pdgId.size(); ++i) {
            if (genPartIdxMother[i] == tau_idx) {
                if (std::abs(pdgId[i]) == 11) has_elec = true;
                else if (std::abs(pdgId[i]) == 13) has_muon = true;
            }
        }
        if (has_muon && !has_elec) { ++nFromTauMu; ++nLeptonicTaus; }
        else if (has_elec && !has_muon) { ++nFromTauEle; ++nLeptonicTaus; }
        else if (!has_muon && !has_elec) { ++nHadronicTaus; }
        else { ++nAmbiguous; }
    }

    return std::make_tuple(nGenTaus, nLeptonicTaus, nHadronicTaus, nFromTauMu, nFromTauEle, nAmbiguous);
}
""")

# To look for two oppositely signed tau tau and bb pairs that have higgs as their mother
ROOT.gInterpreter.Declare("""
std::tuple<bool, bool> classify_Higgs_decay(
    const ROOT::VecOps::RVec<int>& pdgId,
    const ROOT::VecOps::RVec<unsigned int>& statusFlags,
    const ROOT::VecOps::RVec<int>& genPartIdxMother) {

    bool isHbb = false, isHtautau = false;

    // b pairs
    for (size_t i = 0; i < pdgId.size(); ++i) {
        if (std::abs(pdgId[i]) != 5 || !(statusFlags[i] & 1)) continue;
        for (size_t j = i + 1; j < pdgId.size(); ++j) {
            if (std::abs(pdgId[j]) != 5 || !(statusFlags[j] & 1)) continue;
            if (pdgId[i] * pdgId[j] >= 0) continue; // not OS
            int mom1 = genPartIdxMother[i], mom2 = genPartIdxMother[j];
            if (mom1 >= 0 && mom1 == mom2 && mom1 < (int)pdgId.size() && std::abs(pdgId[mom1]) == 25) isHbb = true;
        }
    }

    // tau pairs
    for (size_t i = 0; i < pdgId.size(); ++i) {
        if (std::abs(pdgId[i]) != 15 || !(statusFlags[i] & 1)) continue;
        for (size_t j = i + 1; j < pdgId.size(); ++j) {
            if (std::abs(pdgId[j]) != 15 || !(statusFlags[j] & 1)) continue;
            if (pdgId[i] * pdgId[j] >= 0) continue; // not OS
            int mom1 = genPartIdxMother[i], mom2 = genPartIdxMother[j];
            if (mom1 >= 0 && mom1 == mom2 && mom1 < (int)pdgId.size() && std::abs(pdgId[mom1]) == 25) isHtautau = true;
        }
    }
    return std::make_tuple(isHbb, isHtautau);
}
""")

## This just counts the total number of opposite signed tau pairs


ROOT.gInterpreter.Declare("""
int count_tau_pairs_os(const ROOT::VecOps::RVec<int>& pdgId,
                       const ROOT::VecOps::RVec<unsigned int>& statusFlags) {
    std::vector<int> tau_indices;
    for (size_t i = 0; i < pdgId.size(); ++i)
        if ((statusFlags[i] & 1) && std::abs(pdgId[i]) == 15) tau_indices.push_back(i);

    int count = 0;
    for (size_t i = 0; i < tau_indices.size(); ++i)
        for (size_t j = i + 1; j < tau_indices.size(); ++j)
            if (pdgId[tau_indices[i]] * pdgId[tau_indices[j]] < 0) ++count;
    return count;
}
""")

## This just counts the total number of opposite signed b quark pairs

ROOT.gInterpreter.Declare("""
int count_bb_pairs_os(const ROOT::VecOps::RVec<int>& pdgId,
                      const ROOT::VecOps::RVec<unsigned int>& statusFlags) {
    std::vector<int> b_indices;
    for (size_t i = 0; i < pdgId.size(); ++i)
        if ((statusFlags[i] & 1) && std::abs(pdgId[i]) == 5) b_indices.push_back(i);

    int count = 0;
    for (size_t i = 0; i < b_indices.size(); ++i)
        for (size_t j = i + 1; j < b_indices.size(); ++j)
            if (pdgId[b_indices[i]] * pdgId[b_indices[j]] < 0) ++count;
    return count;
}
""")

## This checks if the event has exactly one tau pair and one b pair

ROOT.gInterpreter.Declare("""
int has_exactly_one_tau_pair_os(const ROOT::VecOps::RVec<int>& pdgId,
                                const ROOT::VecOps::RVec<unsigned int>& statusFlags) {
    std::vector<int> tau_indices;
    for (size_t i = 0; i < pdgId.size(); ++i)
        if ((statusFlags[i] & 1) && std::abs(pdgId[i]) == 15) tau_indices.push_back(i);

    int count = 0;
    for (size_t i = 0; i < tau_indices.size(); ++i)
        for (size_t j = i + 1; j < tau_indices.size(); ++j)
            if (pdgId[tau_indices[i]] * pdgId[tau_indices[j]] < 0) ++count;
    return count == 1 ? 1 : 0;
}

int has_exactly_one_b_pair_os(const ROOT::VecOps::RVec<int>& pdgId,
                              const ROOT::VecOps::RVec<unsigned int>& statusFlags) {
    std::vector<int> b_indices;
    for (size_t i = 0; i < pdgId.size(); ++i)
        if ((statusFlags[i] & 1) && std::abs(pdgId[i]) == 5) b_indices.push_back(i);

    int count = 0;
    for (size_t i = 0; i < b_indices.size(); ++i)
        for (size_t j = i + 1; j < b_indices.size(); ++j)
            if (pdgId[b_indices[i]] * pdgId[b_indices[j]] < 0) ++count;
    return count == 1 ? 1 : 0;
}
""")

ROOT.gInterpreter.Declare("""
int count_higgs_tau_pairs_os(const ROOT::VecOps::RVec<int>& pdgId,
                             const ROOT::VecOps::RVec<unsigned int>& statusFlags,
                             const ROOT::VecOps::RVec<int>& genPartIdxMother) {
    std::vector<int> tau_indices;
    for (size_t i = 0; i < pdgId.size(); ++i)
        if ((statusFlags[i] & 1) && std::abs(pdgId[i]) == 15) {
            int mom = genPartIdxMother[i];
            if (mom >= 0 && std::abs(pdgId[mom]) == 25) tau_indices.push_back(i);
        }

    int count = 0;
    for (size_t i = 0; i < tau_indices.size(); ++i)
        for (size_t j = i + 1; j < tau_indices.size(); ++j) {
            int id1 = pdgId[tau_indices[i]], id2 = pdgId[tau_indices[j]];
            int mom1 = genPartIdxMother[tau_indices[i]], mom2 = genPartIdxMother[tau_indices[j]];
            if (id1 * id2 < 0 && mom1 == mom2) ++count;
        }
    return count;
}

int count_higgs_b_pairs_os(const ROOT::VecOps::RVec<int>& pdgId,
                           const ROOT::VecOps::RVec<unsigned int>& statusFlags,
                           const ROOT::VecOps::RVec<int>& genPartIdxMother) {
    std::vector<int> b_indices;
    for (size_t i = 0; i < pdgId.size(); ++i)
        if ((statusFlags[i] & 1) && std::abs(pdgId[i]) == 5) {
            int mom = genPartIdxMother[i];
            if (mom >= 0 && std::abs(pdgId[mom]) == 25) b_indices.push_back(i);
        }

    int count = 0;
    for (size_t i = 0; i < b_indices.size(); ++i)
        for (size_t j = i + 1; j < b_indices.size(); ++j) {
            int id1 = pdgId[b_indices[i]], id2 = pdgId[b_indices[j]];
            int mom1 = genPartIdxMother[b_indices[i]], mom2 = genPartIdxMother[b_indices[j]];
            if (id1 * id2 < 0 && mom1 == mom2) ++count;
        }
    return count;
}
""")

ROOT.gInterpreter.Declare("""
int count_higgs_bosons(const ROOT::VecOps::RVec<int>& pdgId,
                       const ROOT::VecOps::RVec<unsigned int>& statusFlags) {
    int count = 0;
    for (size_t i = 0; i < pdgId.size(); ++i)
        if ((statusFlags[i] & 1) && pdgId[i] == 25) ++count;
    return count;
}
""")

ROOT.gInterpreter.Declare("""
int countHiggsTauDecays(const ROOT::VecOps::RVec<int>& pdgId,
                        const ROOT::VecOps::RVec<unsigned int>& statusFlags,
                        const ROOT::VecOps::RVec<int>& genPartIdxMother) {
    int count = 0;
    for (size_t i = 0; i < pdgId.size(); ++i) {
        if (std::abs(pdgId[i]) != 15) continue;
        if (!(statusFlags[i] & 1)) continue; // isLastCopy
        int mom_idx = genPartIdxMother[i];
        if (mom_idx >= 0 && mom_idx < (int)pdgId.size() && std::abs(pdgId[mom_idx]) == 25) ++count;
    }
    return count;
}
""")

ROOT.gInterpreter.Declare("""
int countNonHiggsTaus(const ROOT::VecOps::RVec<int>& pdgId,
                      const ROOT::VecOps::RVec<unsigned int>& statusFlags,
                      const ROOT::VecOps::RVec<int>& genPartIdxMother) {
    int count = 0;
    for (size_t i = 0; i < pdgId.size(); ++i) {
        if (std::abs(pdgId[i]) != 15) continue;
        if (!(statusFlags[i] & 1)) continue;
        int mom = genPartIdxMother[i];
        if (mom >= 0 && mom < (int)pdgId.size()) {
            if (std::abs(pdgId[mom]) != 25) ++count;
        } else ++count;
    }
    return count;
}
""")

ROOT.gInterpreter.Declare("""
int classify_event_from_tau_decay(
    const ROOT::VecOps::RVec<int>& pdgId,
    const ROOT::VecOps::RVec<unsigned int>& statusFlags,
    const ROOT::VecOps::RVec<int>& genPartIdxMother) {

    std::vector<int> tau_from_Higgs;
    for (size_t i = 0; i < pdgId.size(); ++i) {
        if (std::abs(pdgId[i]) != 15) continue;
        if ((statusFlags[i] & 1) == 0) continue;
        int tau_mother = genPartIdxMother[i];
        if (tau_mother >= 0 && tau_mother < (int)pdgId.size() && std::abs(pdgId[tau_mother]) == 25)
            tau_from_Higgs.push_back(i);
    }
    if (tau_from_Higgs.size() != 2) return -1;

    auto classify_tau_decay = [&](int tau_idx) -> int {
        for (size_t i = 0; i < pdgId.size(); ++i) {
            if (genPartIdxMother[i] != tau_idx) continue;
            int abs_id = std::abs(pdgId[i]);
            if (abs_id == 11) return 1; // e
            if (abs_id == 13) return 2; // mu
        }
        return 0; // had
    };

    int d1 = classify_tau_decay(tau_from_Higgs[0]);
    int d2 = classify_tau_decay(tau_from_Higgs[1]);
    int nHad = (d1 == 0) + (d2 == 0);
    int nMu  = (d1 == 2) + (d2 == 2);
    int nEle = (d1 == 1) + (d2 == 1);

    if (nHad == 2) return 0;
    if (nHad == 1 && nMu == 1) return 1;
    if (nHad == 1 && nEle == 1) return 2;
    return -1;
}
""")

ROOT.gInterpreter.Declare("""
std::tuple<int, int, int, int, int> muon_match_dm_split(
    const ROOT::VecOps::RVec<float>& Muon_eta,
    const ROOT::VecOps::RVec<float>& Muon_phi,
    const ROOT::VecOps::RVec<float>& Muon_pt,
    const ROOT::VecOps::RVec<bool>& Muon_tightId,
    const ROOT::VecOps::RVec<float>& Muon_pfRelIso04_all,
    const ROOT::VecOps::RVec<float>& Tau_eta,
    const ROOT::VecOps::RVec<float>& Tau_phi,
    const ROOT::VecOps::RVec<int>& Tau_decayMode,
    const ROOT::VecOps::RVec<float>& FatJet_eta,
    const ROOT::VecOps::RVec<float>& FatJet_phi,
    const ROOT::VecOps::RVec<int>& FatJet_btagHbb,
    bool IsoMu27_trigger)
{
    if (!IsoMu27_trigger) return std::make_tuple(0,0,0,0,0);

    int nRecoMuons = 0, nMuons_HTauTau = 0, nMuons_Hbb = 0, nDM0_HTauTau = 0, nDM1_HTauTau = 0;

    auto dR = [](float e1, float p1, float e2, float p2){
        float deta = e1 - e2;
        float dphi = std::fmod(std::fabs(p1 - p2), 2*M_PI);
        if (dphi > M_PI) dphi = 2*M_PI - dphi;
        return std::sqrt(deta*deta + dphi*dphi);
    };

    for (size_t i = 0; i < Muon_pt.size(); ++i) {
        if (!(Muon_pt[i] > 27 && Muon_tightId[i] && Muon_pfRelIso04_all[i] < 0.25)) continue;
        ++nRecoMuons;

        int matched_tau_idx = -1;
        float min_dR_tau = 1e9;
        for (size_t j = 0; j < Tau_eta.size(); ++j) {
            float dist = dR(Muon_eta[i], Muon_phi[i], Tau_eta[j], Tau_phi[j]);
            if (dist < min_dR_tau) { min_dR_tau = dist; matched_tau_idx = (int)j; }
        }

        float min_dR_jet = 1e9;
        for (size_t j = 0; j < FatJet_eta.size(); ++j) {
            if (j >= FatJet_btagHbb.size() || FatJet_btagHbb[j] < 1) continue;
            float dist = dR(Muon_eta[i], Muon_phi[i], FatJet_eta[j], FatJet_phi[j]);
            if (dist < min_dR_jet) min_dR_jet = dist;
        }

        if (min_dR_tau < min_dR_jet) {
            ++nMuons_HTauTau;
            if (matched_tau_idx >= 0 && matched_tau_idx < (int)Tau_decayMode.size()) {
                if (Tau_decayMode[matched_tau_idx] == 0) ++nDM0_HTauTau;
                if (Tau_decayMode[matched_tau_idx] == 1) ++nDM1_HTauTau;
            }
        } else if (min_dR_jet < 1e9) {
            ++nMuons_Hbb;
        }
    }

    return std::make_tuple(nRecoMuons, nMuons_HTauTau, nMuons_Hbb, nDM0_HTauTau, nDM1_HTauTau);
}
""")

# Count leptons from taus that come from a Higgs
ROOT.gInterpreter.Declare("""
std::pair<int,int> count_muons_electrons_from_HiggsTaus(
    const ROOT::VecOps::RVec<int> &pdgId,
    const ROOT::VecOps::RVec<unsigned int> &statusFlags,
    const ROOT::VecOps::RVec<int> &genPartIdxMother
) {
    std::vector<int> higgs_taus;
    for (size_t i = 0; i < pdgId.size(); ++i) {
        if (std::abs(pdgId[i]) == 15 && (statusFlags[i] & 1)) {
            int mom = genPartIdxMother[i];
            if (mom >= 0 && mom < (int)pdgId.size() && std::abs(pdgId[mom]) == 25) {
                higgs_taus.push_back(i);
            }
        }
    }
    int nMu = 0, nEle = 0;
    for (size_t i = 0; i < pdgId.size(); ++i) {
        int absid = std::abs(pdgId[i]);
        if (absid != 11 && absid != 13) continue;
        int parent = genPartIdxMother[i];
        if (parent >= 0 && parent < (int)pdgId.size()) {
            if (std::find(higgs_taus.begin(), higgs_taus.end(), parent) != higgs_taus.end()) {
                if (absid == 13) ++nMu;
                else ++nEle;
            }
        }
    }
    return std::make_pair(nMu, nEle);
}
""")

# ---- Analysis ----
for mass_point, file_list in mass_map.items():
    print(f"\nDEBUGGING: Checking leptonic and hadronic tau decays...")
    rdf = ROOT.RDataFrame("Events", file_list)
    available_columns = {str(c) for c in rdf.GetColumnNames()}  # real Python strings for membership tests
    total_events_all = rdf.Count().GetValue()

    rdf = rdf.Define("tau_stats", "classify_taus_full(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother)") \
             .Define("nGenTaus", "std::get<0>(tau_stats)") \
             .Define("nLeptonicTaus", "std::get<1>(tau_stats)") \
             .Define("nHadronicTaus", "std::get<2>(tau_stats)") \
             .Define("nFromTauMu", "std::get<3>(tau_stats)") \
             .Define("nFromTauEle", "std::get<4>(tau_stats)") \
             .Define("nAmbiguousTaus", "std::get<5>(tau_stats)") \
             .Define("higgs_flags", "classify_Higgs_decay(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother)") \
             .Define("nHiggs", "count_higgs_bosons(GenPart_pdgId, GenPart_statusFlags)") \
             .Define("n_muons_from_HiggsTaus", "count_muons_electrons_from_HiggsTaus(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother).first") \
             .Define("n_electrons_from_HiggsTaus", "count_muons_electrons_from_HiggsTaus(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother).second")

    print("\n Counting GEN-level taus:")
    print("Total taus (isLastCopy):", int(rdf.Sum("nGenTaus").GetValue()))
    print("Leptonic tau decays:    ", int(rdf.Sum("nLeptonicTaus").GetValue()))
    print("tau decays into muon:   ", int(rdf.Sum("nFromTauMu").GetValue()))
    print("tau decays into electron:", int(rdf.Sum("nFromTauEle").GetValue()))
    print("Hadronic tau decays:    ", int(rdf.Sum("nHadronicTaus").GetValue()))
    print("Ambiguous tau decays:   ", int(rdf.Sum("nAmbiguousTaus").GetValue()))

    total_higgs = int(rdf.Sum("nHiggs").GetValue())
    print(f"Total number of Higgs bosons in the sample: {total_higgs:,}")

    rdf = rdf.Define("isHbb", "std::get<0>(higgs_flags)")
    rdf_bb = rdf.Filter("isHbb")
    print("\nEvents with Hbb̄:", rdf_bb.Count().GetValue())

    rdf = rdf.Define("isHtautau", "std::get<1>(higgs_flags)")
    rdf_tautau = rdf.Filter("isHtautau")
    print("Events with Htautau:", rdf_tautau.Count().GetValue())

    rdf = rdf.Define("nTauTauOSPairs", "count_tau_pairs_os(GenPart_pdgId, GenPart_statusFlags)") \
             .Define("nBBOSPairs", "count_bb_pairs_os(GenPart_pdgId, GenPart_statusFlags)") \
             .Define("hasOSPairTau", "has_exactly_one_tau_pair_os(GenPart_pdgId, GenPart_statusFlags)") \
             .Define("hasOSPairB", "has_exactly_one_b_pair_os(GenPart_pdgId, GenPart_statusFlags)") \
             .Define("nHiggsTauTauOSPairs", "count_higgs_tau_pairs_os(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother)") \
             .Define("nHiggsBBOSPairs", "count_higgs_b_pairs_os(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother)")

    n_os_tau_from_higgs = int(rdf.Sum("nHiggsTauTauOSPairs").GetValue())
    n_os_bb_from_higgs = int(rdf.Sum("nHiggsBBOSPairs").GetValue())
    print(f"\n OS ττ pairs from Higgs: {n_os_tau_from_higgs:,}")
    print(f" OS bb̄ pairs from Higgs: {n_os_bb_from_higgs:,}")

    rdf = rdf.Define("channel", "classify_event_from_tau_decay(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother)")
    channel_names_full = {0: "Tau-Tau", 1: "Tau-Muon", 2: "Tau-Electron", -1: "Fully-Leptonic"}

    rdf_ambiguous = rdf.Filter("channel == -1").Define("tau_decay_mode", '''
        std::to_string(nHadronicTaus) + "H_" +
        std::to_string(nFromTauMu) + "Mu_" +
        std::to_string(nFromTauEle) + "Ele_" +
        std::to_string(nAmbiguousTaus) + "Amb"
    ''')
    decay_modes_np = rdf_ambiguous.AsNumpy(["tau_decay_mode"])["tau_decay_mode"]
    decay_counts = collections.Counter(decay_modes_np)

    print("\nTau decay compositions for ambiguous events (channel == -1):\n")
    for mode, count in decay_counts.most_common():
        print(f"{str(mode).replace('_', ', ')}: {count:,} events")

    rdf_amb = rdf.Filter("channel == -1") \
        .Define("nNonHiggsTaus", "countNonHiggsTaus(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother)") \
        .Define("nTausFromHiggs", "countHiggsTauDecays(GenPart_pdgId, GenPart_statusFlags, GenPart_genPartIdxMother)")

    n_non_higgs_taus = rdf_amb.Sum("nNonHiggsTaus").GetValue()
    print(f"GEN-level taus in ambiguous events NOT from Higgs: {int(n_non_higgs_taus):,}")

    total_higgs_taus = rdf_amb.Sum("nTausFromHiggs").GetValue()
    total_amb_events = rdf_amb.Count().GetValue()
    total_gen_taus = rdf_amb.Sum("nGenTaus").GetValue()
    print(f"\nFully - Leptonic events: {total_amb_events:,}")
    print(f"Total GEN-level taus: {total_gen_taus:,}")
    print(f"Total GEN-level taus from Higgs in Fully - Leptonic events: {int(total_higgs_taus):,}")

    rdf_amb_bb = rdf_amb.Filter("isHbb")
    print("\nFully - Leptonic events with Hbb̄:", rdf_amb_bb.Count().GetValue())

    rdf_amb_tautau = rdf_amb.Filter("isHtautau")
    print("Fully - Leptonic events with Htautau:", rdf_amb_tautau.Count().GetValue())

    for ch_id, ch_name in channel_names_full.items():
        count = rdf.Filter(f"channel == {ch_id}").Count().GetValue()
        print(f"  {ch_name:15}: {count:,} events")

    channel_names = {0: "Tau-Tau", 1: "Tau-Muon", 2: "Tau-Electron"}
    group_colors = {"Tau-Tau": "orchid", "Tau-Muon": "seagreen", "Tau-Electron": "dodgerblue"}

    results = []
    total_sum = 0

    baseline_trigger = "HLT_PFHT250_QuadPFJet25_PNet1BTag0p20_PNet1Tauh0p50"
    baseline_col = baseline_trigger

    for ch_id, ch_name in channel_names.items():
        print(f"Filtering events for channel: {ch_name} (ID {ch_id})")
        df_chan = rdf.Filter(f"channel == {ch_id}")
        total_events_in_channel = df_chan.Count().GetValue()
        print(f"  Total events: {total_events_in_channel:,}")
        total_sum += total_events_in_channel

        if baseline_col not in available_columns:
            print(f"  Baseline trigger '{baseline_col}' not found in columns. Skipping {ch_name}.")
            continue

        total_baseline = df_chan.Filter(f"{baseline_col} == 1").Count().GetValue()
        if total_baseline == 0 or total_events_in_channel == 0:
            print(f"  Skipping {ch_name} due to 0 baseline or total events.")
            continue

        # Stacked absolute counts
        stacked_data = []
        for trig in triggers:
            if trig not in available_columns:
                continue
            total_pass = df_chan.Filter(f"{trig} == 1").Count().GetValue()
            both_pass = df_chan.Filter(f"{baseline_col} == 1 && {trig} == 1").Count().GetValue()
            exclusive = total_pass - both_pass
            stacked_data.append((trig, both_pass, exclusive))

        if stacked_data:
            triggers_sorted, both_counts, exclusive_counts = zip(*sorted(stacked_data, key=lambda x: x[0]))
            x = np.arange(len(triggers_sorted))
            fig, ax = plt.subplots(figsize=(16, 10))
            bar_width = 0.5
            ax.bar(x, both_counts, width=bar_width, label="Both (Overlap with baseline)", color="mediumseagreen")
            ax.bar(x, exclusive_counts, width=bar_width, bottom=both_counts, label="Exclusive to this trigger", color="salmon")
            ax.set_xticks(x)
            ax.set_xticklabels(triggers_sorted, rotation=90, fontsize=8)
            max_height = max([b + e for b, e in zip(both_counts, exclusive_counts)]) if both_counts else 1
            ax.set_ylim(0, 1.2 * max_height)
            ax.set_ylabel("Number of Events")
            ax.set_title(f"{mass_point} - {ch_name} (Baseline: {baseline_trigger})", fontsize=14)
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.6, axis="y")
            plt.tight_layout()
            os.makedirs(f"plots/{mass_point}/gains/", exist_ok=True)
            plt.savefig(f"plots/{mass_point}/gains/trigger_stacked_absolute_{ch_id}.png", dpi=150)
            plt.close()

        # Efficiency comparison
        gain_data = []
        for trig in triggers:
            if trig not in available_columns:
                continue
            total_pass = df_chan.Filter(f"{trig} == 1").Count().GetValue()
            both_pass = df_chan.Filter(f"{baseline_col} == 1 && {trig} == 1").Count().GetValue()
            overlap_eff = both_pass / total_events_in_channel
            trig_eff = total_pass / total_events_in_channel
            baseline_eff = total_baseline / total_events_in_channel
            gain_data.append((trig, overlap_eff, trig_eff, baseline_eff))

        if gain_data:
            triggers_sorted, overlaps, trigs, baselines = zip(*sorted(gain_data, key=lambda x: x[1], reverse=True))
            x = np.arange(len(triggers_sorted))
            fig, ax = plt.subplots(figsize=(16, 10))
            bar_width = 0.25
            ax.bar(x - bar_width, overlaps, width=bar_width, label="Overlap Efficiency", color="mediumseagreen")
            ax.bar(x, trigs, width=bar_width, label="Trigger Efficiency", color="cornflowerblue")
            ax.bar(x + bar_width, baselines, width=bar_width, label="Baseline Efficiency", color="goldenrod")
            ax.set_xticks(x)
            ax.set_xticklabels(triggers_sorted, rotation=90, fontsize=8)
            ax.set_ylabel("Efficiency (fraction of all events in channel)")
            ax.set_yticks(np.linspace(0, 1, num=11))
            ax.set_title(f"{mass_point} - {ch_name} (Baseline: {baseline_trigger})", fontsize=14)
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.6, axis="y")
            plt.tight_layout()
            os.makedirs(f"plots/{mass_point}/gains/", exist_ok=True)
            plt.savefig(f"plots/{mass_point}/gains/trigger_eff_comparison_{ch_id}.png", dpi=150)
            plt.close()

        # Gains relative to baseline
        gain_data = []
        for trig in triggers:
            if trig not in available_columns:
                continue
            total_pass = df_chan.Filter(f"{trig} == 1").Count().GetValue()
            both_pass = df_chan.Filter(f"{baseline_col} == 1 && {trig} == 1").Count().GetValue()
            exclusive_gain = total_pass - both_pass
            overlap_gain = both_pass
            gain_data.append((trig, overlap_gain / total_baseline, exclusive_gain / total_baseline))

        if gain_data:
            triggers_sorted, gains, exclusives = zip(*sorted(gain_data, key=lambda x: x[1], reverse=True))
            x = np.arange(len(triggers_sorted))
            fig, ax = plt.subplots(figsize=(14, 10))
            ax.bar(x - 0.15, gains, width=0.3, label="Overlap Gain", color="mediumseagreen")
            ax.bar(x + 0.15, exclusives, width=0.3, label="Exclusive Gain", color="salmon")
            ax.set_xticks(x)
            ax.set_xticklabels(triggers_sorted, rotation=90, fontsize=8)
            ax.set_ylabel("Gain (fraction of baseline)")
            ax.set_yticks(np.linspace(0, 1, num=11))
            ax.set_title(f"{mass_point} - {ch_name} (Baseline: {baseline_trigger})", fontsize=14)
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.6, axis="y")
            plt.tight_layout()
            os.makedirs(f"plots/{mass_point}/gains/", exist_ok=True)
            plt.savefig(f"plots/{mass_point}/gains/trigger_gains_{ch_id}.png", dpi=150)
            plt.close()

        # Final per-trigger printouts
        for trig in triggers:
            if trig in available_columns:
                passed = df_chan.Filter(f"{trig} == 1").Count().GetValue()
                denom = total_events_in_channel if total_events_in_channel else 1
                eff = passed / denom
                err = np.sqrt(eff * max(1 - eff, 0.0) / denom)
                print(f"    Trigger {trig}: passed = {passed}, efficiency = {format_scientific(eff, err)}")
                results.append({"Trigger": trig, "Channel": ch_name, "Efficiency": eff, "Uncertainty": err})
            else:
                print(f"    Trigger {trig} not found in columns")

    print(f"  Total events of interest from all channels (mass {mass_point}): {total_sum:,}")

    # Summary plot
    df_eff = pd.DataFrame(results)
    if not df_eff.empty:
        df_sorted = df_eff.sort_values(by="Efficiency", ascending=False).reset_index(drop=True)
        os.makedirs(f"plots/{mass_point}", exist_ok=True)
        fig, ax = plt.subplots(figsize=(18, 10))
        triggers_unique = df_sorted["Trigger"].unique()
        x = np.arange(len(triggers_unique))
        width = 0.25
        for i, (channel, group) in enumerate(df_sorted.groupby("Channel")):
            values = group.set_index("Trigger").reindex(triggers_unique)
            ax.bar(x + i * width, values["Efficiency"], width,
                   yerr=values["Uncertainty"], capsize=5,
                   label=channel, color=group_colors[channel])
        ax.set_xticks(x + width)
        ax.set_xticklabels(triggers_unique, rotation=90, fontsize=10)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Efficiency")
        ax.set_title(f"Trigger Efficiencies by Channel (mass {mass_point} GeV)", fontsize=16, pad=25)
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)
        ax.legend(title="Channel", fontsize=12)
        mplhep.cms.label("", data=False, com=13.6, year=2022, ax=ax, fontsize=14)
        plt.tight_layout()
        plt.savefig(f"plots/{mass_point}/trigger_eff_channels.png", dpi=150)
        plt.close()

# Timing
end_time = time.time()
elapsed_time = end_time - start_time
h, rem = divmod(elapsed_time, 3600)
m, s = divmod(rem, 60)
print(f"\n Total execution time: {int(h):02}:{int(m):02}:{s:05.2f} (hh:mm:ss)")
