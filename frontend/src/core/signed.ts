// Signed photos that news organisations supplied to IPTC as public samples. The full files stay on
// IPTC's server; only small credited previews ship with the app. `confirmed` records whether the
// signer passed the trust-list check when this list was made. The app re-checks every file it opens.
export interface SignedImage {
  publisher: string;
  title: string;
  credit: string;
  confirmed: boolean;
  size: string;
  url: string;
  thumb: string;
}

const BASE = "https://iptc.org/std/MediaProvenance/SampleContent/";

export const SIGNED: SignedImage[] = [
  { publisher: "Agence France-Presse", title: "The Eiffel Tower seen through rain at the Paris Olympics", credit: "AFP", confirmed: true, size: "14.7 MB", url: BASE + "AFP/AFPPhotoSigned4Iptc.jpg", thumb: "library/afp-paris.jpg" },
  { publisher: "CBC/Radio-Canada", title: "A televised leaders' debate", credit: "Robert Short/CBC", confirmed: true, size: "2.3 MB", url: BASE + "CBC-Radio-Canada/c2pa_Leaders20debate.jpg", thumb: "library/cbc-debate.jpg" },
  { publisher: "CBC/Radio-Canada", title: "Sign for an official US ballot drop box", credit: "Yvette Brend/CBC", confirmed: true, size: "651 KB", url: BASE + "CBC-Radio-Canada/c2pa_US_ballot_box_sign.jpg", thumb: "library/cbc-ballot-box.jpg" },
  { publisher: "CBC/Radio-Canada", title: "A Metro Vancouver board meeting", credit: "Ben Nelms/CBC", confirmed: true, size: "3.5 MB", url: BASE + "CBC-Radio-Canada/c2pa_Jun28.MVRD240.jpg", thumb: "library/cbc-vancouver.jpg" },
  { publisher: "CBC/Radio-Canada", title: "A Harris supporter holds a campaign sign", credit: "Michelle Song/CBC", confirmed: true, size: "3.5 MB", url: BASE + "CBC-Radio-Canada/c2pa_IMG_1707281.jpg", thumb: "library/cbc-harris.jpg" },
  { publisher: "CBC/Radio-Canada", title: "People wait in line at a Trump rally", credit: "Rhianna Schmunk/CBC", confirmed: true, size: "7.0 MB", url: BASE + "CBC-Radio-Canada/c2pa_trump_rally.jpg", thumb: "library/cbc-trump-rally.jpg" },
  { publisher: "CBC/Radio-Canada", title: "US election signs in a shop window", credit: "Andrew Lee/CBC", confirmed: true, size: "1.8 MB", url: BASE + "CBC-Radio-Canada/c2pa_election_sentiment.jpg", thumb: "library/cbc-shop-window.jpg" },
  { publisher: "CBC/Radio-Canada", title: "A person with a handmade sign on a park bench", credit: "Andrew Lee/CBC", confirmed: true, size: "6.0 MB", url: BASE + "CBC-Radio-Canada/c2pa_DSC01525.jpg", thumb: "library/cbc-bench.jpg" },
  { publisher: "RTÉ", title: "Coloured ribbons, a signing test image", credit: "RTÉ", confirmed: true, size: "129 KB", url: BASE + "RT%C3%89/rte_signed_image.jpg", thumb: "library/rte-ribbons.jpg" },
  { publisher: "Deutsche Welle", title: "Cleaning the Natibindini statue", credit: "Deutsche Welle", confirmed: false, size: "1.8 MB", url: BASE + "DW/Natibindini_statue_c2pa.jpg", thumb: "library/dw-statue.jpg" },
  { publisher: "NTB", title: "A cargo ship aground beside a house", credit: "NTB", confirmed: false, size: "6.7 MB", url: BASE + "NTB/signed_gNsnMIJeudM.jpg", thumb: "library/ntb-ship.jpg" },
  { publisher: "Radio New Zealand", title: "A kiwi chick held by a handler", credit: "RNZ", confirmed: false, size: "380 KB", url: BASE + "RNZ/rnz-kiwi-signed.jpg", thumb: "library/rnz-kiwi.jpg" },
];
